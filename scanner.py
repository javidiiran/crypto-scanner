#!/usr/bin/env python3
"""Scanner 9 - Kraken Futures multi-timeframe MACD scanner.

Signals are generated exclusively by closed-candle MACD rules on 1h, 15m
and 5m. RSI, MACD, and exhaustion values are display-only; only the closed-candle
MACD rules can create, confirm, filter, or reject a signal. SQZMOM remains
an exhaustion-score input and is not plotted in Telegram charts.
"""
from __future__ import annotations
import json, logging, math, os, sys, time, tempfile
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import requests
from requests.adapters import HTTPAdapter

VERSION = "Scanner 9"
KRAKEN = "https://futures.kraken.com"
CHARTS = f"{KRAKEN}/api/charts/v1"
INSTRUMENTS = f"{KRAKEN}/derivatives/api/v3/instruments"
TICKERS = f"{KRAKEN}/derivatives/api/v3/tickers"
TF = "15m"
INTERVAL = 900_000
CANDLE_LIMIT = 5000
WORKERS = max(2, min(24, int(os.getenv("SCAN_WORKERS", "12"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
STATE_KEY = "scanner9_macd_mtf_v1"
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
RSI_PERIOD = 14
RSI_SIGNAL_PERIOD = 9  # EMA signal line plotted with RSI on the 1H chart
CHART_CANDLES = 50
EXHAUSTION_TF = "1h"

# LazyBear SQZMOM source inputs (visual chart + exhaustion component only)
BB_LENGTH, BB_MULT = 20, 2.0
KC_LENGTH, KC_MULT = 20, 1.5
USE_TRUE_RANGE = True

# LuxAlgo SMC source defaults (BTC chart only)
SMC_INTERNAL_ENABLED = True
SMC_SWING_ENABLED = True
SMC_INTERNAL_LENGTH = 5
SMC_SWING_LENGTH = 50
SMC_OB_ATR_LENGTH = 200
SMC_OB_FILTER = "ATR"
SMC_OB_MITIGATION = "HIGHLOW"
SMC_OB_DISPLAY_COUNT = 5
SMC_MAX_ACTIVE_FVGS = (500 - 2 * SMC_OB_DISPLAY_COUNT) // 2
SMC_FVG_ENABLED = True
SMC_FVG_AUTO_THRESHOLD = True

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("scanner9")
S = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=max(20, WORKERS * 2),
                       pool_maxsize=max(20, WORKERS * 2),
                       max_retries=0, pool_block=True)
S.mount("https://", _ADAPTER)
S.mount("http://", _ADAPTER)
S.headers.update({"User-Agent":"Scanner9/1.0", "Accept":"application/json"})



@dataclass(frozen=True)
class Candle:
    time:int; open:float; high:float; low:float; close:float; volume:float=0.0

@dataclass
class OrderBlock:
    # Keep LuxAlgo's raw parsedHighs/parsedLows exactly as stored. On a high-
    # volatility candle Pine deliberately swaps these two values; do not
    # normalize them before applying the source's mitigation comparisons.
    bar_high:float; bar_low:float; bias:int; source_index:int; created_index:int

def get_json(url, params=None, attempts=4):
    err=None
    for i in range(attempts):
        try:
            r=S.get(url,params=params,timeout=20)
            if r.status_code in (429,500,502,503,504): raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status(); d=r.json()
            if not isinstance(d,dict) or d.get("result")=="error": raise RuntimeError(f"Bad API payload: {d}")
            return d
        except Exception as e:
            err=e
            if i+1<attempts: time.sleep(.6*(i+1))
    raise RuntimeError(f"GET failed {url}: {err}")

def get_instruments():
    """Return currently tradeable, non-expired Kraken Futures instruments."""
    data=get_json(INSTRUMENTS)
    out=[]
    now=datetime.now().astimezone()
    for x in data.get("instruments",[]):
        sym=str(x.get("symbol","")).upper()
        if not sym or x.get("tradeable") is not True:
            continue
        if x.get("suspended") is True or x.get("postOnly") is True or x.get("isExpired") is True:
            continue
        # Dated contracts can remain in /instruments after their last trading time.
        last_time=x.get("lastTradingTime") or x.get("expiryTime") or x.get("expirationTime")
        if last_time:
            try:
                expiry=datetime.fromisoformat(str(last_time).replace("Z", "+00:00"))
                if expiry.tzinfo is None:
                    expiry=expiry.replace(tzinfo=now.tzinfo)
                if expiry <= now:
                    continue
            except (TypeError, ValueError):
                # An unparseable expiry is incomplete instrument data: skip this contract only.
                LOG.warning("%s skipped: invalid contract expiry %r", sym, last_time)
                continue
        out.append(sym)
    return sorted(set(out))

def sma(v,n):
    out=[None]*len(v)
    for i in range(n-1,len(v)):
        w=v[i-n+1:i+1]
        if all(x is not None for x in w): out[i]=sum(w)/n
    return out

def rolling_extreme(v,n,fn):
    out=[None]*len(v)
    for i in range(n-1,len(v)): out[i]=fn(v[i-n+1:i+1])
    return out

def linreg(v,n):
    out=[None]*len(v); xm=(n-1)/2; den=sum((x-xm)**2 for x in range(n))
    for i in range(n-1,len(v)):
        w=v[i-n+1:i+1]
        if any(x is None for x in w): continue
        ym=sum(w)/n; slope=sum((x-xm)*(w[x]-ym) for x in range(n))/den
        out[i]=ym+slope*(n-1-xm)
    return out

def population_stdev(values, n):
    """Pine ta.stdev(source, length) default biased=true (population deviation)."""
    out=[None]*len(values)
    for i in range(n-1,len(values)):
        w=values[i-n+1:i+1]
        if any(x is None for x in w):
            continue
        mean=sum(w)/n
        out[i]=math.sqrt(sum((x-mean)**2 for x in w)/n)
    return out

def sqzmom(c):
    """Exact LazyBear SQZMOM_LB source calculations on the supplied bars.

    The original Pine source literally uses `multKC` in the BB deviation
    expression (`dev = multKC * stdev(...)`), leaving its `mult` input unused.
    That source quirk is deliberately preserved rather than corrected.
    Returns histogram values and the exact four-color histogram classification.
    """
    close=[x.close for x in c]
    high=[x.high for x in c]
    low=[x.low for x in c]

    # BB calculations are included as in the source even though only the
    # histogram color is used by Scanner 10.2's signal rules.
    bb_basis=sma(close,BB_LENGTH)
    bb_sd=population_stdev(close,BB_LENGTH)
    bb_dev=[None if x is None else KC_MULT*x for x in bb_sd]
    upper_bb=[None if bb_basis[i] is None or bb_dev[i] is None else bb_basis[i]+bb_dev[i] for i in range(len(c))]
    lower_bb=[None if bb_basis[i] is None or bb_dev[i] is None else bb_basis[i]-bb_dev[i] for i in range(len(c))]

    # KC: source uses `tr` when useTrueRange is enabled.
    ranges=true_ranges(c)
    if not USE_TRUE_RANGE:
        ranges=[x.high-x.low for x in c]
    kc_basis=sma(close,KC_LENGTH)
    range_ma=sma(ranges,KC_LENGTH)
    upper_kc=[None if kc_basis[i] is None or range_ma[i] is None else kc_basis[i]+range_ma[i]*KC_MULT for i in range(len(c))]
    lower_kc=[None if kc_basis[i] is None or range_ma[i] is None else kc_basis[i]-range_ma[i]*KC_MULT for i in range(len(c))]

    # Squeeze state from the original Pine predicates (not a substitute signal).
    squeeze_state=[None]*len(c)
    for i in range(len(c)):
        if None in (upper_bb[i],lower_bb[i],upper_kc[i],lower_kc[i]):
            continue
        sqz_on=lower_bb[i]>lower_kc[i] and upper_bb[i]<upper_kc[i]
        sqz_off=lower_bb[i]<lower_kc[i] and upper_bb[i]>upper_kc[i]
        squeeze_state[i]="SQZ_ON" if sqz_on else ("SQZ_OFF" if sqz_off else "NO_SQZ")

    # val = linreg(close - avg(avg(highest(high,20),lowest(low,20)),sma(close,20)),20,0)
    highest_high=rolling_extreme(high,KC_LENGTH,max)
    lowest_low=rolling_extreme(low,KC_LENGTH,min)
    close_sma=sma(close,KC_LENGTH)
    source=[None]*len(c)
    for i in range(len(c)):
        if highest_high[i] is not None and lowest_low[i] is not None and close_sma[i] is not None:
            range_mid=(highest_high[i]+lowest_low[i])/2.0
            source[i]=close[i]-(range_mid+close_sma[i])/2.0
    hist=linreg(source,KC_LENGTH)

    colors=[None]*len(c)
    for i,value in enumerate(hist):
        if value is None:
            continue
        previous=hist[i-1] if i>0 and hist[i-1] is not None else 0.0  # nz(val[1])
        if value>0:
            colors[i]="LIGHT_GREEN" if value>previous else "DARK_GREEN"
        else:
            colors[i]="LIGHT_RED" if value<previous else "DARK_RED"
    return hist,colors

def true_ranges(c):
    out=[]
    for i,x in enumerate(c):
        out.append(x.high-x.low if i==0 else max(x.high-x.low,abs(x.high-c[i-1].close),abs(x.low-c[i-1].close)))
    return out

def rma(values,n):
    out=[None]*len(values)
    if len(values)<n:return out
    cur=sum(values[:n])/n;out[n-1]=cur
    for i in range(n,len(values)):
        cur=(cur*(n-1)+values[i])/n;out[i]=cur
    return out

def pine_leg_values(c, length):
    """Port LuxAlgo's leg(size) pivot-state calculation on closed candles."""
    n=len(c); legs=[0]*n; state=0
    highs=[x.high for x in c]; lows=[x.low for x in c]
    for i in range(n):
        if i>=length:
            pivot_i=i-length
            recent_high=max(highs[i-length+1:i+1])
            recent_low=min(lows[i-length+1:i+1])
            new_leg_high=highs[pivot_i]>recent_high
            new_leg_low=lows[pivot_i]<recent_low
            if new_leg_high:
                state=0
            elif new_leg_low:
                state=1
        legs[i]=state
    return legs

def pine_pivot_levels(c, length):
    """Return the current LuxAlgo pivot-high/low values on every chart bar."""
    legs=pine_leg_values(c,length)
    highs=[x.high for x in c]; lows=[x.low for x in c]
    out_high=[None]*len(c); out_low=[None]*len(c)
    pivot_high=None; pivot_low=None; previous_leg=legs[0] if legs else 0
    for i in range(1,len(c)):
        if legs[i]!=previous_leg:
            candidate=i-length
            if candidate>=0:
                if legs[i]==1:
                    pivot_low=lows[candidate]
                else:
                    pivot_high=highs[candidate]
        previous_leg=legs[i]
        out_high[i]=pivot_high
        out_low[i]=pivot_low
    if out_high:
        out_high[0]=None; out_low[0]=None
    return out_high,out_low

def build_order_blocks(c, length=SMC_INTERNAL_LENGTH, kind="internal"):
    """Port LuxAlgo structure gating, OB extraction, 100-item storage,
    mitigation, and the newest-five display selection.

    Internal structure has an additional mandatory LuxAlgo confluence gate:
    its current pivot must differ from the current swing pivot. This is
    independent of the optional candle-confluence input (false by default).
    """
    n=len(c)
    if n<max(SMC_OB_ATR_LENGTH,length)+2:
        return []
    atr=rma(true_ranges(c),SMC_OB_ATR_LENGTH)
    parsed_high=[]; parsed_low=[]
    for i,bar in enumerate(c):
        high_volatility=atr[i] is not None and (bar.high-bar.low)>=2.0*atr[i]
        # LuxAlgo intentionally swaps these parsed values on high-volatility bars.
        parsed_high.append(bar.low if high_volatility else bar.high)
        parsed_low.append(bar.high if high_volatility else bar.low)

    legs=pine_leg_values(c,length)
    if kind == "internal":
        swing_high_levels,swing_low_levels=pine_pivot_levels(c,SMC_SWING_LENGTH)
    else:
        swing_high_levels=swing_low_levels=None
    pivot_high=None; pivot_low=None
    pivot_high_index=-1; pivot_low_index=-1
    pivot_high_crossed=False; pivot_low_crossed=False
    active=[]; previous_leg=legs[0]
    for i in range(1,n):
        if legs[i]!=previous_leg:
            candidate=i-length
            if candidate>=0:
                if legs[i]==1:  # BULLISH_LEG: new pivot low
                    pivot_low=c[candidate].low
                    pivot_low_index=candidate
                    pivot_low_crossed=False
                else:           # BEARISH_LEG: new pivot high
                    pivot_high=c[candidate].high
                    pivot_high_index=candidate
                    pivot_high_crossed=False
        previous_leg=legs[i]

        # LuxAlgo displayStructure(true) requires internal pivot != swing pivot.
        # Pine comparisons against na do not pass a conditional, so both levels
        # must be initialized before an internal OB can be stored.
        high_extra=(kind != "internal" or
                    (pivot_high is not None and swing_high_levels[i] is not None
                     and pivot_high != swing_high_levels[i]))
        low_extra=(kind != "internal" or
                   (pivot_low is not None and swing_low_levels[i] is not None
                    and pivot_low != swing_low_levels[i]))

        # displayStructure() uses close crossover/crossunder and stores the
        # extremal parsed candle from pivot.barIndex up to (excluding) bar_index.
        if (high_extra and pivot_high is not None and not pivot_high_crossed
                and c[i-1].close<=pivot_high and c[i].close>pivot_high):
            pivot_high_crossed=True
            if i>pivot_high_index:
                idx=min(range(max(0,pivot_high_index),i),key=lambda k:parsed_low[k])
                active.insert(0,OrderBlock(parsed_high[idx],parsed_low[idx],1,idx,i))
                if len(active)>100:
                    active.pop()

        if (low_extra and pivot_low is not None and not pivot_low_crossed
                and c[i-1].close>=pivot_low and c[i].close<pivot_low):
            pivot_low_crossed=True
            if i>pivot_low_index:
                idx=max(range(max(0,pivot_low_index),i),key=lambda k:parsed_high[k])
                active.insert(0,OrderBlock(parsed_high[idx],parsed_low[idx],-1,idx,i))
                if len(active)>100:
                    active.pop()

        # LuxAlgo HIGHLOW mitigation is strict: bearish high > parsed barHigh;
        # bullish low < parsed barLow. Raw parsed field order is preserved.
        survivors=[]
        for ob in active:
            invalid=(ob.bias==-1 and c[i].high>ob.bar_high) or (ob.bias==1 and c[i].low<ob.bar_low)
            if not invalid:
                survivors.append(ob)
        active=survivors

    return [(kind,ob) for ob in active[:SMC_OB_DISPLAY_COUNT]]

def build_fvg_boxes(c):
    """Port LuxAlgo's same-timeframe FVG conditions and strict mitigation.

    With the user's 15m chart timeframe and blank FVG timeframe input,
    timeframe.change() is true on each 15m bar. request.security(...,
    lookahead_on) supplies previous-bar OHLC plus current and two-bars-back
    values exactly as referenced by the supplied Pine source.
    """
    if not SMC_FVG_ENABLED or len(c)<3:
        return []
    boxes=[]
    cumulative_abs_delta=0.0
    # Suffix extrema make Pine's later-bar mitigation checks O(n), not O(n^2).
    suffix_min_low=[float("inf")]*len(c)
    suffix_max_high=[float("-inf")]*len(c)
    for j in range(len(c)-1,-1,-1):
        suffix_min_low[j]=min(c[j].low,suffix_min_low[j+1] if j+1<len(c) else float("inf"))
        suffix_max_high[j]=max(c[j].high,suffix_max_high[j+1] if j+1<len(c) else float("-inf"))
    for i in range(1,len(c)):
        previous=c[i-1]
        delta=((previous.close-previous.open)/(previous.open*100.0)) if previous.open else 0.0
        cumulative_abs_delta+=abs(delta)
        if i<2:
            continue
        # Pine: ta.cum(abs(newTimeframe ? barDeltaPercent : 0))/bar_index*2
        threshold=(cumulative_abs_delta/i*2.0) if SMC_FVG_AUTO_THRESHOLD else 0.0
        two_back=c[i-2]

        bullish=(c[i].low>two_back.high and previous.close>two_back.high and delta>threshold)
        bearish=(c[i].high<two_back.low and previous.close<two_back.low and -delta>threshold)

        if bullish:
            top=c[i].low
            bottom=two_back.high
            # deleteFairValueGaps(): bullish gap is removed only on low < bottom.
            mitigated=(suffix_min_low[i+1]<bottom) if i+1<len(c) else False
            if not mitigated:
                boxes.append(("fvg",OrderBlock(top,bottom,1,i-2,i)))

        if bearish:
            # Preserve LuxAlgo's UDT field order exactly: top=currentHigh,
            # bottom=last2Low. Although these numeric values are inverted,
            # deleteFairValueGaps() compares later high strictly to this `top`.
            top=c[i].high
            bottom=two_back.low
            mitigated=(suffix_max_high[i+1]>top) if i+1<len(c) else False
            if not mitigated:
                boxes.append(("fvg",OrderBlock(top,bottom,-1,i-2,i)))

    # LuxAlgo draws each logical FVG as two box objects. TradingView's
    # max_boxes_count=500 is shared with the OB drawings (up to five Internal
    # and five Swing OBs), so only the newest FVGs fitting the remaining
    # drawing-object budget can be visible.
    return boxes[-SMC_MAX_ACTIVE_FVGS:][::-1]

def build_all_smc_boxes(c):
    boxes=[]
    if SMC_INTERNAL_ENABLED:
        boxes.extend(build_order_blocks(c,SMC_INTERNAL_LENGTH,"internal"))
    if SMC_SWING_ENABLED:
        boxes.extend(build_order_blocks(c,SMC_SWING_LENGTH,"swing"))
    if SMC_FVG_ENABLED:
        boxes.extend(build_fvg_boxes(c))
    return boxes

def ob_price_bounds(ob):
    """Geometric price interval of an OB, independent of Pine's raw field order."""
    return min(ob.bar_high,ob.bar_low), max(ob.bar_high,ob.bar_low)

def ticker_map():
    rows=get_json(TICKERS).get("tickers",[]); out={}
    for r in rows:
        sym=str(r.get("symbol","")).upper()
        try:
            if r.get("change24h") is not None:
                ch=float(r["change24h"])
            elif r.get("last") is not None and r.get("open24h") is not None:
                last=float(r["last"]); opened=float(r["open24h"])
                ch=(last/opened-1.0)*100.0 if opened else None
            else:
                ch=None
            if ch is not None and not math.isfinite(ch):
                ch=None
        except (TypeError,ValueError,ZeroDivisionError):
            ch=None
        if sym:
            out[sym]=ch
    return out

def change_1h(c):
    if len(c)<5:return None
    w=c[-5:]
    if any(w[i].time-w[i-1].time!=INTERVAL for i in range(1,5)):return None
    return (w[-1].close/w[0].close-1)*100 if w[0].close else None

def fmt(v): return "N/A" if v is None else f"{v:+.2f}%"

def telegram(text):
    token=os.getenv("TELEGRAM_BOT_TOKEN","").strip(); chat=os.getenv("TELEGRAM_CHAT_ID","").strip()
    if not token or not chat:
        LOG.warning("Telegram secrets missing; report follows\n%s",text)
        return False

    # Telegram message limit is 4096 characters. Split only at line boundaries.
    chunks=[]; current=""
    for line in text.splitlines():
        candidate=(current+"\n"+line) if current else line
        if len(candidate)>3900 and current:
            chunks.append(current); current=line
        else: current=candidate
    if current: chunks.append(current)

    url=f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk_no, chunk in enumerate(chunks, 1):
        delivered=False
        for attempt in range(1, 4):
            try:
                # Separate connect/read timeouts: Telegram can take longer to
                # answer while the scan itself remains bounded.
                r=S.post(url, json={"chat_id":chat,"text":chunk,
                                    "parse_mode":"HTML",
                                    "disable_web_page_preview":True},
                         timeout=(10, 45))
                if r.status_code == 429:
                    try: wait=float(r.json().get("parameters",{}).get("retry_after", 2))
                    except (TypeError, ValueError): wait=2
                    LOG.warning("Telegram rate limited chunk %d; retrying in %.1fs", chunk_no, wait)
                    if attempt < 3:
                        time.sleep(min(max(wait, 1), 30))
                        continue
                r.raise_for_status()
                payload=r.json()
                if not payload.get("ok"):
                    raise RuntimeError(f"Telegram rejected chunk {chunk_no}: {payload}")
                delivered=True
                break
            except (requests.Timeout, requests.ConnectionError) as e:
                LOG.warning("Telegram network timeout/error for chunk %d (attempt %d/3): %s",
                            chunk_no, attempt, e)
                if attempt < 3:
                    time.sleep(attempt * 3)
            except Exception:
                LOG.exception("Telegram send failed for chunk %d (attempt %d/3)", chunk_no, attempt)
                if attempt < 3:
                    time.sleep(attempt * 2)
        if not delivered:
            # Do not mark signals as sent in state.json. The next scheduled
            # scan can retry the same closed-candle signals.
            LOG.error("Telegram delivery failed for chunk %d/%d; signal state was not advanced",
                      chunk_no, len(chunks))
            return False
    return True

def rsi_series(candles, period=RSI_PERIOD):
    """Return Wilder RSI for every closed candle, preserving warm-up history."""
    out=[None]*len(candles)
    if len(candles)<period+1:
        return out
    changes=[candles[i].close-candles[i-1].close for i in range(1,len(candles))]
    gains=[max(x,0.0) for x in changes]
    losses=[max(-x,0.0) for x in changes]
    avg_gain=sum(gains[:period])/period
    avg_loss=sum(losses[:period])/period
    def value(gain, loss):
        if loss==0:
            return 100.0 if gain>0 else 50.0
        if gain==0:
            return 0.0
        rs=gain/loss
        return 100.0-(100.0/(1.0+rs))
    out[period]=value(avg_gain,avg_loss)
    for i in range(period,len(changes)):
        avg_gain=((period-1)*avg_gain+gains[i])/period
        avg_loss=((period-1)*avg_loss+losses[i])/period
        out[i+1]=value(avg_gain,avg_loss)
    return out


def render_rsi_macd_charts(symbol, candles, output_dir):
    """Render separate 1h price+RSI/EMA-signal and price+MACD charts over 50 closed bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if len(candles)<RSI_PERIOD+1 or len(candles)<MACD_SLOW+MACD_SIGNAL+2:
        raise RuntimeError(f"{symbol}: insufficient 1h candles for RSI/MACD charts")
    start=len(candles)-CHART_CANDLES
    view=candles[start:]
    if len(view)!=CHART_CANDLES:
        raise RuntimeError(f"{symbol}: chart window is not exactly {CHART_CANDLES} closed candles")
    xs=list(range(CHART_CANDLES))
    labels=[time.strftime("%m-%d %H:%M",time.gmtime(b.time/1000)) for b in view]
    all_rsi=rsi_series(candles,RSI_PERIOD)
    all_rsi_signal=ema(all_rsi,RSI_SIGNAL_PERIOD)
    rsi_values=all_rsi[start:]
    rsi_signal_values=all_rsi_signal[start:]
    macd_values=macd_histogram(candles)[start:]
    if (len(rsi_values)!=CHART_CANDLES or len(rsi_signal_values)!=CHART_CANDLES
        or len(macd_values)!=CHART_CANDLES
        or any(v is None for v in rsi_values+rsi_signal_values+macd_values)):
        raise RuntimeError(f"{symbol}: RSI/Signal/MACD warm-up incomplete in visible {CHART_CANDLES}-bar window")

    def draw_price(ax):
        for x,bar in zip(xs,view):
            color="#26A69A" if bar.close>=bar.open else "#EF5350"
            ax.vlines(x,bar.low,bar.high,color=color,linewidth=1.0,zorder=3)
            body_low=min(bar.open,bar.close)
            body_h=max(abs(bar.close-bar.open),max(abs(bar.close),1.0)*0.000015)
            ax.add_patch(Rectangle((x-0.31,body_low),0.62,body_h,
                                   facecolor=color,edgecolor=color,linewidth=0.7,zorder=4))
        lows=[b.low for b in view]; highs=[b.high for b in view]
        span=max(max(highs)-min(lows),max(highs)*0.001)
        ax.set_ylim(min(lows)-span*0.08,max(highs)+span*0.08)
        ax.set_xlim(-0.8,CHART_CANDLES-0.2)
        ax.set_ylabel("Price",color="#D1D5DB")
        ax.tick_params(axis="y",colors="#D1D5DB",labelsize=8)
        ax.grid(True,color="#374151",alpha=0.55,linewidth=0.5)
        for spine in ax.spines.values(): spine.set_color("#4B5563")

    def style_indicator(ax):
        ax.set_xlim(-0.8,CHART_CANDLES-0.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels,rotation=55,ha="right",fontsize=7,color="#D1D5DB")
        ax.tick_params(axis="y",colors="#D1D5DB",labelsize=8)
        ax.grid(True,axis="y",color="#374151",alpha=0.55,linewidth=0.5)
        for spine in ax.spines.values(): spine.set_color("#4B5563")

    # Price + RSI chart.
    fig,(price_ax,ind_ax)=plt.subplots(2,1,figsize=(13,8),dpi=150,
        gridspec_kw={"height_ratios":[3,1]},sharex=True)
    fig.patch.set_facecolor("#111827")
    for ax in (price_ax,ind_ax): ax.set_facecolor("#111827")
    draw_price(price_ax)
    price_ax.set_title(f"{symbol} | 1H | Last {CHART_CANDLES} CLOSED candles | RSI(14) + EMA Signal({RSI_SIGNAL_PERIOD})",
                       color="white",fontsize=13,pad=12)
    ind_ax.plot(xs,rsi_values,color="#F59E0B",linewidth=1.5,label="RSI(14)")
    ind_ax.plot(xs,rsi_signal_values,color="#38BDF8",linewidth=1.35,label=f"RSI Signal EMA({RSI_SIGNAL_PERIOD})")
    ind_ax.legend(loc="upper left",fontsize=8,facecolor="#1F2937",edgecolor="#4B5563",labelcolor="white")
    ind_ax.axhline(70,color="#EF5350",linewidth=0.8,linestyle="--")
    ind_ax.axhline(30,color="#26A69A",linewidth=0.8,linestyle="--")
    ind_ax.axhline(50,color="#9CA3AF",linewidth=0.5,alpha=0.7)
    ind_ax.set_ylim(0,100); ind_ax.set_ylabel("RSI",color="#D1D5DB")
    style_indicator(ind_ax)
    fig.tight_layout()
    rsi_path=os.path.join(output_dir,f"{symbol.replace('/','_')}_1h_rsi.png")
    fig.savefig(rsi_path,facecolor=fig.get_facecolor(),bbox_inches="tight")
    plt.close(fig)

    # Price + MACD histogram chart.
    fig,(price_ax,ind_ax)=plt.subplots(2,1,figsize=(13,8),dpi=150,
        gridspec_kw={"height_ratios":[3,1]},sharex=True)
    fig.patch.set_facecolor("#111827")
    for ax in (price_ax,ind_ax): ax.set_facecolor("#111827")
    draw_price(price_ax)
    price_ax.set_title(f"{symbol} | 1H | Last {CHART_CANDLES} CLOSED candles | MACD(12,26,9)",
                       color="white",fontsize=13,pad=12)
    colors=["#26A69A" if v>=0 else "#EF5350" for v in macd_values]
    ind_ax.bar(xs,macd_values,width=0.72,color=colors,edgecolor=colors,linewidth=0.4)
    ind_ax.axhline(0,color="#D1D5DB",linewidth=0.8)
    ind_ax.set_ylabel("MACD Hist",color="#D1D5DB")
    style_indicator(ind_ax)
    fig.tight_layout()
    macd_path=os.path.join(output_dir,f"{symbol.replace('/','_')}_1h_macd.png")
    fig.savefig(macd_path,facecolor=fig.get_facecolor(),bbox_inches="tight")
    plt.close(fig)
    return rsi_path,macd_path

def telegram_photo(path, caption):
    token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat=os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        LOG.warning("Telegram secrets missing; cannot send chart %s", path)
        return False
    url=f"https://api.telegram.org/bot{token}/sendPhoto"
    for attempt in range(1, 4):
        try:
            with open(path, "rb") as photo:
                r=S.post(url, data={"chat_id":chat, "caption":caption[:1024]},
                         files={"photo":(os.path.basename(path), photo, "image/png")},
                         timeout=(15, 90))
            if r.status_code == 429:
                try: wait=float(r.json().get("parameters",{}).get("retry_after", 2))
                except (TypeError, ValueError): wait=2
                if attempt < 3:
                    time.sleep(min(max(wait, 1), 30)); continue
            r.raise_for_status()
            payload=r.json()
            if not payload.get("ok"):
                raise RuntimeError(f"Telegram rejected photo: {payload}")
            return True
        except Exception as e:
            LOG.warning("Telegram photo failed (%d/3) %s: %s", attempt, path, e)
            if attempt < 3: time.sleep(attempt * 2)
    return False

def rsi_last_closed(candles, period=14):
    """Wilder RSI calculated only from the supplied fully closed candles."""
    if len(candles)<period+1:
        return None
    changes=[candles[i].close-candles[i-1].close for i in range(1,len(candles))]
    gains=[max(x,0.0) for x in changes]
    losses=[max(-x,0.0) for x in changes]
    avg_gain=sum(gains[:period])/period
    avg_loss=sum(losses[:period])/period
    for i in range(period,len(changes)):
        avg_gain=((period-1)*avg_gain+gains[i])/period
        avg_loss=((period-1)*avg_loss+losses[i])/period
    if avg_loss==0:
        return 100.0 if avg_gain>0 else 50.0
    if avg_gain==0:
        return 0.0
    rs=avg_gain/avg_loss
    return 100.0-(100.0/(1.0+rs))

def exhaustion_score(candles, direction):
    """Directional trend-exhaustion score (0-100), using closed bars only.

    Components are deliberately separated to avoid counting the same signal twice:
    RSI level (40), price/rotation evidence (40), and SQZMOM histogram decay (20).
    """
    if direction not in ("BUY","SELL") or len(candles)<30:
        raise ValueError("Insufficient closed candles for exhaustion calculation")
    rsi=rsi_last_closed(candles,14)
    if rsi is None:
        raise ValueError("RSI unavailable for exhaustion calculation")

    # 40 points: directional RSI extreme. Intermediate levels are graded, not binary.
    if direction=="BUY":
        rsi_points=40 if rsi>=80 else 30 if rsi>=75 else 20 if rsi>=70 else 10 if rsi>=65 else 0
    else:
        rsi_points=40 if rsi<=20 else 30 if rsi<=25 else 20 if rsi<=30 else 10 if rsi<=35 else 0

    # 40 points: four independent price/rotation observations, 10 points each.
    recent=candles[-7:]
    closes=[x.close for x in recent]
    last=recent[-1]
    direction_sign=1 if direction=="BUY" else -1
    rotation_points=0

    # A sequence of countertrend closes (3 bars = 10; 2 bars = 5).
    counter=[(closes[i]-closes[i-1])*direction_sign<0 for i in range(len(closes)-3,len(closes))]
    if len(counter)==3 and all(counter):
        rotation_points+=10
    elif len(counter)>=2 and all(counter[-2:]):
        rotation_points+=5

    # Break of the preceding three-bar price structure in the countertrend direction.
    prior=candles[-4:-1]
    if direction=="BUY" and last.close<min(x.low for x in prior):
        rotation_points+=10
    elif direction=="SELL" and last.close>max(x.high for x in prior):
        rotation_points+=10

    # Rejection wick: upper wick for a weakening BUY, lower wick for a weakening SELL.
    candle_range=max(last.high-last.low,1e-12)
    upper_wick=last.high-max(last.open,last.close)
    lower_wick=min(last.open,last.close)-last.low
    close_pos=(last.close-last.low)/candle_range
    if direction=="BUY" and upper_wick/candle_range>=0.50 and close_pos<=0.40:
        rotation_points+=10
    elif direction=="SELL" and lower_wick/candle_range>=0.50 and close_pos>=0.60:
        rotation_points+=10

    # Loss of directional price momentum: compare the latest 3-bar move with the prior 3-bar move.
    if len(candles)>=7 and candles[-4].close and candles[-7].close:
        prior_move=direction_sign*(candles[-4].close/candles[-7].close-1.0)
        recent_move=direction_sign*(candles[-1].close/candles[-4].close-1.0)
        if prior_move>0 and recent_move<prior_move:
            rotation_points+=10

    # 20 points: decay or reversal in SQZMOM directional histogram magnitude.
    hist,_=sqzmom(candles)
    valid_hist=[x for x in hist[-4:] if x is not None]
    sqz_points=0
    if len(valid_hist)>=2:
        directional=[direction_sign*x for x in valid_hist]
        if directional[-1]<=0:
            sqz_points=20
        else:
            declining=0
            for i in range(len(directional)-1,0,-1):
                if directional[i]<directional[i-1]:
                    declining+=1
                else:
                    break
            sqz_points=20 if declining>=3 else 14 if declining==2 else 7 if declining==1 else 0

    total=min(100,rsi_points+rotation_points+sqz_points)
    return {
        "score":int(round(total)),
        "rsi":round(float(rsi),2),
        "rsi_points":rsi_points,
        "rotation_points":rotation_points,
        "sqzmom_points":sqz_points,
    }

def find_btc_symbol(symbols):
    """Prefer Kraken's BTC perpetual contract, then its inverse BTC contract."""
    for candidate in ("PF_XBTUSD", "PI_XBTUSD"):
        if candidate in symbols:
            return candidate
    candidates=[x for x in symbols if "XBT" in x or "BTC" in x]
    return sorted(candidates)[0] if candidates else None


# LuxAlgo SMC and SQZMOM palette are used only by BTC chart generation.
SMC_COLORS = {
    ("internal", 1): "#3179F5", ("internal", -1): "#F77C80",
    ("swing", 1): "#1848CC", ("swing", -1): "#B22833",
    ("fvg", 1): "#00FF68", ("fvg", -1): "#FF0008",
}
SQZMOM_COLORS = {
    "LIGHT_GREEN": "#00FF00", "DARK_GREEN": "#008000",
    "LIGHT_RED": "#FF0000", "DARK_RED": "#800000",
}

def fetch_tf(symbol, timeframe, interval, count, min_candles=60):
    """Return only fully closed, contiguous candles for one timeframe."""
    d = get_json(f"{CHARTS}/trade/{symbol}/{timeframe}", {"count": count})
    now = int(time.time() * 1000)
    by = {}
    for x in d.get("candles", []):
        try:
            t = int(float(x["time"]))
            t = t * 1000 if t < 100_000_000_000 else t
            c = Candle(t, float(x["open"]), float(x["high"]), float(x["low"]),
                       float(x["close"]), float(x.get("volume", 0) or 0))
            vals = (c.open, c.high, c.low, c.close, c.volume)
            if (c.time + interval <= now and all(math.isfinite(v) for v in vals)
                and c.high >= max(c.open, c.close, c.low)
                and c.low <= min(c.open, c.close, c.high)):
                by[t] = c
        except (KeyError, TypeError, ValueError):
            continue
    rows = [by[t] for t in sorted(by)]
    # MACD/RSI/exhaustion and the 1h RSI/MACD chart warm-up use closed bars.
    if len(rows) < min_candles:
        raise RuntimeError(f"{symbol}: insufficient closed {timeframe} candles ({len(rows)} < {min_candles})")
    expected = (now // interval) * interval - interval
    if expected - rows[-1].time > interval:
        raise RuntimeError(f"{symbol}: delayed {timeframe} candles")
    # Gaps in history are not fatal to signal calculation if the latest bars
    # are contiguous, but a gap in the recent calculation window is.
    if any(b.time-a.time != interval for a,b in zip(rows[-4:], rows[-3:])):
        raise RuntimeError(f"{symbol}: recent candle gap in {timeframe}")
    return rows

def ema(values, length):
    """Pine ta.ema-compatible recursive EMA, seeded from first valid source value."""
    out=[None]*len(values)
    alpha=2.0/(length+1.0)
    current=None
    for i,value in enumerate(values):
        if value is None:
            continue
        value=float(value)
        current=value if current is None else alpha*value+(1.0-alpha)*current
        out[i]=current
    return out

def macd_histogram(candles):
    """MACD histogram using Pine ta.ema initialization/recursion semantics."""
    closes=[x.close for x in candles]
    fast,slow=ema(closes,MACD_FAST),ema(closes,MACD_SLOW)
    line=[None if fast[i] is None or slow[i] is None else fast[i]-slow[i]
          for i in range(len(closes))]
    signal_line=ema(line,MACD_SIGNAL)
    return [None if line[i] is None or signal_line[i] is None
            else line[i]-signal_line[i] for i in range(len(line))]

def macd_color(candles):
    """Histogram sign determines red/green family; shade is immaterial."""
    h = macd_histogram(candles)
    if len(h) < 2 or h[-1] is None or h[-2] is None:
        raise RuntimeError("MACD not warmed up")
    return "GREEN" if h[-1] >= 0 else "RED"

def evaluate_macd_signal(c1h, c15m, c5m):
    c1, c15, c5 = macd_color(c1h), macd_color(c15m), macd_histogram(c5m)
    if len(c5) < 2 or c5[-1] is None or c5[-2] is None:
        return None
    last = "GREEN" if c5[-1] >= 0 else "RED"
    prev = "GREEN" if c5[-2] >= 0 else "RED"
    if c1 == c15 == last == "GREEN" and prev == "RED":
        return "BUY"
    if c1 == c15 == last == "RED" and prev == "GREEN":
        return "SELL"
    return None

def change_percent(candles, bars_back):
    if len(candles) <= bars_back or candles[-bars_back-1].close == 0:
        return None
    return (candles[-1].close / candles[-bars_back-1].close - 1.0) * 100.0

def daily_report_number(state, now=None):
    now = now or datetime.now(ZoneInfo("Asia/Tehran"))
    day = now.date().isoformat()
    if state.get("_daily_report_date") != day:
        state["_daily_report_date"] = day
        state["_daily_report_count"] = 0
    return int(state.get("_daily_report_count", 0)) + 1, day

def signal_sort_key(item, direction, changes):
    value = changes.get(item["symbol"])
    if value is None:
        return (1, 0.0, item["symbol"])
    return (0, -value if direction == "BUY" else value, item["symbol"])

def make_report(signals, btc_symbol, btc_status, changes, scan_number):
    # If BTC itself has incomplete data, keep the other valid symbols in the
    # report; use deterministic BUY-then-SELL groups and mark BTC fields N/A.
    aligned_direction = ("BUY" if btc_status["1h_color"] == "GREEN" else "SELL") if btc_status else "BUY"
    aligned=[x for x in signals if x["direction"]==aligned_direction]
    opposite=[x for x in signals if x["direction"] != aligned_direction]
    aligned.sort(key=lambda x: signal_sort_key(x,aligned_direction,changes))
    opposite_direction="SELL" if aligned_direction=="BUY" else "BUY"
    opposite.sort(key=lambda x: signal_sort_key(x,opposite_direction,changes))
    if btc_status:
        btc_macd=(f"BTC MACD: 1H {'🟢' if btc_status['1h_color']=='GREEN' else '🔴'} {btc_status['1h_color']} | "
                  f"15M {'🟢' if btc_status['15m_color']=='GREEN' else '🔴'} {btc_status['15m_color']} | "
                  f"5M {'🟢' if btc_status['5m_color']=='GREEN' else '🔴'} {btc_status['5m_color']}")
        btc_rsi=(f"BTC RSI: 1H {btc_status['1h_rsi']:.1f} | 15M {btc_status['15m_rsi']:.1f} | "
                 f"5M {btc_status['5m_rsi']:.1f}")
        btc_1h=fmt(btc_status.get("1h_change"))
    else:
        btc_macd="BTC MACD: 1H N/A | 15M N/A | 5M N/A"
        btc_rsi="BTC RSI: 1H N/A | 15M N/A | 5M N/A"
        btc_1h="N/A"
    lines=[f"Scanner 9 | Report #{scan_number}",btc_macd,btc_rsi,
           f"BTC 24H: {fmt(changes.get(btc_symbol))} | 1H: {btc_1h}",""]
    for group in (aligned,opposite):
        for x in group:
            icon="🟢" if x["direction"]=="BUY" else "🔴"
            lines.extend([f"{icon} {x['direction']} — {x['symbol']}",
                          f"24H: {fmt(changes.get(x['symbol']))}",
                          f"1H: {fmt(x['change1h'])}",
                          f"RSI 1H: {x['rsi1h']:.1f}",
                          f"Exhaustion 15M: {x['exhaustion15m']}/100",
                          f"Exhaustion 1H: {x['exhaustion1h']}/100",""])
    return "\n".join(lines).strip(),aligned+opposite

def send_symbol_chart_pair(symbol):
    """Fetch closed 1h bars and send this symbol's RSI chart, then MACD chart."""
    with tempfile.TemporaryDirectory(prefix="scanner9_charts_") as tmp:
        bars=fetch_tf(symbol,"1h",3_600_000,500,min_candles=60)
        rsi_path,macd_path=render_rsi_macd_charts(symbol,bars,tmp)
        rsi_ok=telegram_photo(rsi_path,f"{symbol} | 1H price + RSI(14) + EMA Signal({RSI_SIGNAL_PERIOD}) | Last {CHART_CANDLES} CLOSED 1H candles")
        macd_ok=telegram_photo(macd_path,f"{symbol} | 1H price + MACD(12,26,9) | Last {CHART_CANDLES} CLOSED 1H candles")
        return rsi_ok and macd_ok

def scan_one(symbol):
    c1h=fetch_tf(symbol,"1h",3_600_000,500)
    c15=fetch_tf(symbol,"15m",900_000,CANDLE_LIMIT)
    c5=fetch_tf(symbol,"5m",300_000,500)
    direction=evaluate_macd_signal(c1h,c15,c5)
    if not direction:
        return None
    # Every field required in a signal card must be available for this symbol.
    change1h=change_percent(c1h,1)
    change24h=change_percent(c1h,24)
    rsi1h=rsi_last_closed(c1h,RSI_PERIOD)
    if change1h is None or change24h is None or rsi1h is None:
        raise RuntimeError(f"{symbol}: incomplete 1h change/RSI data")
    # Display-only exhaustion calculations: any failure skips this symbol only.
    e15=exhaustion_score(c15,direction)
    e1h=exhaustion_score(c1h,direction)
    return {"symbol":symbol,"direction":direction,
            "change1h":change1h,"change24h":change24h,"rsi1h":rsi1h,
            "exhaustion15m":e15["score"],"exhaustion1h":e1h["score"],
            "candle_time":c5[-1].time}

def run():
    symbols = get_instruments()
    if not symbols:
        raise RuntimeError("Kraken returned no tradable Futures symbols")
    btc_symbol=find_btc_symbol(symbols)
    if not btc_symbol:
        LOG.warning("BTC Futures contract unavailable; scanning other contracts without BTC reference")
    LOG.info("%s scanning %d Kraken Futures contracts",VERSION,len(symbols))
    signals, failures = [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(scan_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                item = fut.result()
                if item:
                    signals.append(item)
            except Exception as exc:
                failures.append((sym, str(exc)))
                LOG.warning("%s skipped: %s", sym, exc)
    if failures:
        LOG.warning("Partial market scan: %d/%d symbols failed", len(failures), len(symbols))

    if not signals:
        LOG.info("No MACD signals on this scan")
        return 0

    # BTC is one symbol in the market, not a dependency that may cancel other
    # valid signals. If its data is incomplete, report other symbols with BTC=N/A.
    btc_status=None
    try:
        if not btc_symbol:
            raise RuntimeError("BTC Futures contract not listed")
        btc_1h=fetch_tf(btc_symbol,"1h",3_600_000,500)
        btc_15=fetch_tf(btc_symbol,"15m",900_000,CANDLE_LIMIT)
        btc_5=fetch_tf(btc_symbol,"5m",300_000,500)
        btc_rsi_values=(rsi_last_closed(btc_1h,RSI_PERIOD),
                        rsi_last_closed(btc_15,RSI_PERIOD),
                        rsi_last_closed(btc_5,RSI_PERIOD))
        btc_1h_change=change_percent(btc_1h,1)
        if any(v is None for v in btc_rsi_values) or btc_1h_change is None:
            raise RuntimeError("BTC: incomplete status data")
        btc_status={"1h_color":macd_color(btc_1h),"15m_color":macd_color(btc_15),
                    "5m_color":macd_color(btc_5),"1h_rsi":btc_rsi_values[0],
                    "15m_rsi":btc_rsi_values[1],"5m_rsi":btc_rsi_values[2],
                    "1h_change":btc_1h_change}
    except Exception as exc:
        LOG.warning("%s skipped as BTC reference for this scan: %s",btc_symbol,exc)
        # BTC's own signal is removed if BTC reference data is incomplete.
        signals=[x for x in signals if x["symbol"] != btc_symbol]
        if not signals:
            LOG.info("No reportable signals after skipping incomplete BTC data")
            return 0

    try:
        changes=ticker_map()
    except Exception as exc:
        LOG.warning("Ticker endpoint unavailable; using closed-candle 24H changes: %s",exc)
        changes={}
    # Candle-derived 24H change is the fallback for a missing ticker row/value.
    for item in signals:
        if changes.get(item["symbol"]) is None:
            changes[item["symbol"]]=item["change24h"]
    if changes.get(btc_symbol) is None and btc_status:
        try:
            changes[btc_symbol]=change_percent(btc_1h,24)
        except Exception:
            changes[btc_symbol]=None
    state = load_state()
    scan_number, day = daily_report_number(state)
    report, ordered_signals = make_report(signals, btc_symbol, btc_status, changes, scan_number)

    # Send the complete text report first. Then BTC's RSI/MACD pair, followed
    # by the same pair for every signal in report order. A chart failure is
    # isolated to that symbol and never prevents later symbols from sending.
    if not telegram(report):
        raise RuntimeError("Telegram text report delivery failed")
    chart_symbols=[]
    if btc_symbol:
        chart_symbols.append(btc_symbol)
    else:
        LOG.warning("BTC chart pair skipped: no BTC Futures contract found")
    chart_symbols.extend(item["symbol"] for item in ordered_signals)
    for chart_symbol in chart_symbols:
        try:
            if not send_symbol_chart_pair(chart_symbol):
                LOG.warning("Chart pair partially/fully undelivered for %s",chart_symbol)
        except Exception as exc:
            LOG.warning("Charts skipped for %s; continuing with next symbol: %s",chart_symbol,exc)
    state["_daily_report_date"] = day
    state["_daily_report_count"] = scan_number
    save_state(state)
    LOG.info("Delivered report #%d with %d signals", scan_number, len(ordered_signals))
    if failures:
        LOG.warning("Partial scan: %d symbols skipped", len(failures))
    return 0

def load_state():
    try:
        value = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}

def save_state(value):
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)

def self_test():
    global macd_color, macd_histogram
    # Deterministically exercise the directional color-family rules without
    # depending on a particular synthetic price path's EMA warm-up behavior.
    original_color, original_hist = macd_color, macd_histogram
    try:
        c1h = [Candle(i * 3_600_000, 1, 1, 1, 1) for i in range(40)]
        c15 = [Candle(i * 900_000, 1, 1, 1, 1) for i in range(40)]
        c5 = [Candle(i * 300_000, 1, 1, 1, 1) for i in range(40)]
        color_map = {id(c1h): "GREEN", id(c15): "GREEN"}
        macd_color = lambda bars: color_map[id(bars)]
        hist_map = {id(c5): [-1.0, 1.0]}
        macd_histogram = lambda bars: hist_map[id(bars)]
        assert evaluate_macd_signal(c1h, c15, c5) == "BUY"

        color_map[id(c1h)] = color_map[id(c15)] = "RED"
        hist_map[id(c5)] = [1.0, -1.0]
        assert evaluate_macd_signal(c1h, c15, c5) == "SELL"

        hist_map[id(c5)] = [1.0, 1.0]
        assert evaluate_macd_signal(c1h, c15, c5) is None
        hist_map[id(c5)] = [-1.0, -1.0]
        assert evaluate_macd_signal(c1h, c15, c5) is None
    finally:
        macd_color, macd_histogram = original_color, original_hist

    # Ranking: strongest daily gain first for BUY, deepest daily loss first for SELL.
    btc = {"1h_color": "GREEN", "15m_color": "RED", "5m_color": "GREEN",
           "1h_rsi": 50.0, "15m_rsi": 50.0, "5m_rsi": 50.0, "1h_change": 0.0}
    signals = [
        {"symbol":"BUY_A", "direction":"BUY", "change1h":0.0, "rsi1h":50.0,
         "exhaustion15m":10, "exhaustion1h":20},
        {"symbol":"BUY_B", "direction":"BUY", "change1h":0.0, "rsi1h":50.0,
         "exhaustion15m":10, "exhaustion1h":20},
        {"symbol":"SELL_A", "direction":"SELL", "change1h":0.0, "rsi1h":50.0,
         "exhaustion15m":10, "exhaustion1h":20},
    ]
    report, ordered = make_report(signals, "PF_XBTUSD", btc,
                                  {"PF_XBTUSD":1.0,"BUY_A":2.0,"BUY_B":5.0,"SELL_A":-4.0}, 1)
    assert [x["symbol"] for x in ordered] == ["BUY_B", "BUY_A", "SELL_A"]
    assert "BTC MACD: 1H 🟢 GREEN" in report

    state = {}
    assert daily_report_number(state, datetime(2026, 11, 26, 23, 59, tzinfo=ZoneInfo("Asia/Tehran")))[0] == 1
    state["_daily_report_date"] = "2026-11-26"
    state["_daily_report_count"] = 4
    assert daily_report_number(state, datetime(2026, 11, 27, 0, 0, tzinfo=ZoneInfo("Asia/Tehran")))[0] == 1
    # Pine ta.ema starts from the first valid source value, not an SMA seed.
    seeded=ema([10.0,20.0,30.0],3)
    assert seeded[0] == 10.0
    assert abs(seeded[1] - 15.0) < 1e-12
    assert abs(seeded[2] - 22.5) < 1e-12

    # Missing BTC reference must not remove valid non-BTC signals.
    missing_btc_report, missing_btc_order=make_report(signals,"PF_XBTUSD",None,
        {"BUY_A":2.0,"BUY_B":5.0,"SELL_A":-4.0},2)
    assert len(missing_btc_order)==3 and "BTC MACD: 1H N/A" in missing_btc_report

    print("Scanner 9 self-tests passed")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        run()
