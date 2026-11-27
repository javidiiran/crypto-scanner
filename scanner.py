#!/usr/bin/env python3
"""Scanner 10.3 - Kraken Futures 15m LuxAlgo SMC + TradingView Technical Ratings + MACD.

LuxAlgo SMC attribution: Smart Money Concepts [LuxAlgo], Pine Script v5,
source previously supplied by the user under CC BY-NC-SA 4.0. This is an
independent Python port of the relevant Internal Structure / OB logic; it is
not the original TradingView drawing/UI code and is not endorsed by LuxAlgo.

Uses only closed Kraken Futures candles for the SMC/MACD calculations. Rebuilds
active Internal and Swing OB boxes from the preserved LuxAlgo implementation,
checks six closed 15m bars for wick/body contact and last-close breakout, then
requires TradingView Technical Ratings All (15m) and directional MACD agreement.
A 5m Technical Ratings All check is the final confirmation during a 30-minute
pending window. A successful Telegram delivery starts a shared 60-minute
per-symbol cooldown. The 4-hour EMA50 HTF bias remains informational only;
its value is included in reports, preserving Scanner 1 FVG Sniper
request.security lookahead_off behavior on the latest realtime 15m bar.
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

VERSION = "Scanner 10.3"
KRAKEN = "https://futures.kraken.com"
CHARTS = f"{KRAKEN}/api/charts/v1"
INSTRUMENTS = f"{KRAKEN}/derivatives/api/v3/instruments"
TICKERS = f"{KRAKEN}/derivatives/api/v3/tickers"
TF = "15m"
INTERVAL = 900_000
FINAL_TF = "5m"
FINAL_INTERVAL = 300_000
FINAL_PENDING_MS = 30 * 60 * 1000
SCAN_INTERVAL_SECONDS = 120
TV_SCAN = "https://scanner.tradingview.com/crypto/scan"
FINAL_COOLDOWN_MS = 60 * 60 * 1000
HTF_TF = "4h"
HTF_INTERVAL = 14_400_000
CANDLE_LIMIT = 5000  # Kraken Futures chart endpoint maximum; longer warm-up improves Pine parity.
FINAL_CANDLE_LIMIT = 500  # 5m confirmation only needs a short warm-up.
HTF_CANDLE_LIMIT = 1000
HTF_EMA_LEN = 50
EXHAUSTION_TF = "1h"
EXHAUSTION_INTERVAL = 3_600_000
EXHAUSTION_CANDLE_LIMIT = 300
EXHAUSTION_15M_BLOCK = 60
EXHAUSTION_1H_BLOCK = 75
BTC_OB_RETRY_ATTEMPTS = 3
BTC_OB_RETRY_DELAY_SECONDS = 2
MAX_CANDLE_AGE_MS = INTERVAL
WORKERS = max(2, min(24, int(os.getenv("SCAN_WORKERS", "12"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
STATE_KEY = "scanner10_3_smc_tv_all15_macd_tv_all5_v1"


# LuxAlgo SMC source defaults / user-approved overrides.
SMC_INTERNAL_ENABLED = True
SMC_SWING_ENABLED = True  # Scanner 10.2 explicitly includes Swing OB boxes.
SMC_INTERNAL_LENGTH = 5
SMC_SWING_LENGTH = 50
SMC_OB_ATR_LENGTH = 200
SMC_OB_FILTER = "ATR"
SMC_OB_MITIGATION = "HIGHLOW"
# LuxAlgo's source defaults: the last five active boxes are displayed for each
# OB family. FVGs are independent and may remain active up to TradingView's
# drawing-object ceiling.
SMC_OB_DISPLAY_COUNT = 5
# Each logical FVG is drawn as two Pine boxes; OB families consume up to 10.
# Respect indicator max_boxes_count=500 across all visible SMC boxes.
SMC_MAX_ACTIVE_FVGS = 0
SMC_FVG_ENABLED = False  # Scanner 10.3: FVG is disabled.
SMC_FVG_AUTO_THRESHOLD = True

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("scanner10")
S = requests.Session()
# The scanner fetches many contracts concurrently. The requests default pool
# size (10) is too small for the worker count and causes pool-discard warnings.
_ADAPTER = HTTPAdapter(pool_connections=max(20, WORKERS * 2),
                        pool_maxsize=max(20, WORKERS * 2),
                        max_retries=0, pool_block=True)
S.mount("https://", _ADAPTER)
S.mount("http://", _ADAPTER)
S.headers.update({"User-Agent":"Scanner10/1.0", "Accept":"application/json"})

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
    data=get_json(INSTRUMENTS)
    out=[]
    for x in data.get("instruments",[]):
        sym=str(x.get("symbol","")).upper()
        if not sym or x.get("tradeable") is False or x.get("suspended") is True: continue
        # The endpoint lists Kraken Futures contracts (perpetual and dated).
        # Keep every tradeable, non-suspended contract; do not restrict to PF_/PI_.
        out.append(sym)
    return sorted(set(out))


def fetch_candles(symbol, timeframe=TF, interval=INTERVAL, count=CANDLE_LIMIT):
    """Fetch only fully closed Kraken Futures candles for the requested timeframe."""
    d=get_json(f"{CHARTS}/trade/{symbol}/{timeframe}", {"count":count})
    now=int(time.time()*1000); by={}
    for x in d.get("candles",[]):
        try:
            t=int(float(x["time"])); t=t*1000 if t<100_000_000_000 else t
            c=Candle(t,float(x["open"]),float(x["high"]),float(x["low"]),float(x["close"]),float(x.get("volume",0) or 0))
            vals=(c.open,c.high,c.low,c.close,c.volume)
            if c.time+interval<=now and all(math.isfinite(v) for v in vals) and c.high>=max(c.open,c.close,c.low) and c.low<=min(c.open,c.close,c.high): by[t]=c
        except (KeyError,TypeError,ValueError): continue
    rows=[by[t] for t in sorted(by)]
    minimum=max(220,SMC_OB_ATR_LENGTH+2) if timeframe==TF else HTF_EMA_LEN+5
    if len(rows)<minimum: raise RuntimeError(f"{symbol}: insufficient closed {timeframe} candles ({len(rows)})")
    expected=(now//interval)*interval-interval
    if expected-rows[-1].time>interval: raise RuntimeError(f"{symbol}: delayed {timeframe} candles")
    for a,b in zip(rows,rows[1:]):
        if b.time-a.time != interval: raise RuntimeError(f"{symbol}: candle gap in {timeframe} history")
    return rows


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


def register_pending_signal(pending, signal, cooldowns, now_ms):
    """Reset the 30-minute pending window on every qualifying initial signal."""
    symbol=signal["symbol"]
    if int(cooldowns.get(symbol,0) or 0)>now_ms:
        return False
    old=pending.get(symbol)
    if isinstance(old,dict) and old.get("confirmed_at"):
        return False
    candle_time=int(signal.get("candle_time",0) or 0)
    pending[symbol]={
        "direction":signal["direction"],
        "candle_time":candle_time,
        "started_at":now_ms,
        "expires_at":now_ms+FINAL_PENDING_MS,
        "signal":signal,
        "confirmed_at":None,
    }
    return True


def ob_price_bounds(ob):
    """Geometric price interval of an OB, independent of Pine's raw field order."""
    return min(ob.bar_high,ob.bar_low), max(ob.bar_high,ob.bar_low)


def nearest_valid_order_block(blocks, price):
    """Return the nearest active box; ties go to the most recently created."""
    if not blocks: return None
    def rank(item):
        lo,hi=ob_price_bounds(item[1])
        distance=0.0 if lo<=price<=hi else min(abs(price-lo),abs(price-hi))
        return (distance,-item[1].created_index)
    return min(blocks,key=rank)


def touched_boxes_by_six_candles(boxes,candles):
    """Return all wick/body contacts in the six latest closed bars.

    A contact is eligible even when it occurred before the OB became confirmed
    and visible on the chart; the active box is evaluated against the complete
    six-bar signal window exactly as specified for Scanner 10.3.
    """
    start=max(0,len(candles)-6)
    found=[]
    for kind,ob in boxes:
        lo,hi=ob_price_bounds(ob)
        hits=[(idx,c) for idx,c in enumerate(candles[start:],start)
              if c.high>=lo and c.low<=hi]
        if hits:
            found.append((kind,ob,hits))
    return found


def update_btc_nearest_ob_context(context, candles, boxes):
    """Store nearest OB/Swing OB/FVG plus any opposing-color six-bar contacts."""
    if not context or not candles: return False
    price=candles[-1].close
    nearest=nearest_valid_order_block(boxes,price)
    touched=touched_boxes_by_six_candles(boxes,candles)
    context["opposing_box_touches"]=[]
    context["last_six_candles"]=[]
    biases={ob.bias for _,ob,_ in touched}
    if len(biases)>1:
        context["last_six_candles"]=[{"index":len(candles)-6+j,"time":bar.time,
            "open":bar.open,"high":bar.high,"low":bar.low,"close":bar.close}
            for j,bar in enumerate(candles[-6:])]
        context["opposing_box_touches"]=[
            {"type":kind,"bias":ob.bias,"low":ob_price_bounds(ob)[0],"high":ob_price_bounds(ob)[1],
             "candles":[{"index":idx,"time":bar.time,"high":bar.high,"low":bar.low,"close":bar.close} for idx,bar in hits]}
            for kind,ob,hits in touched]
    if nearest is None:
        context.update({"nearest_ob_type":None,"nearest_ob_bias":None,"nearest_ob_low":None,
                        "nearest_ob_high":None,"nearest_ob_distance":None})
        return False
    kind,ob=nearest; lo,hi=ob_price_bounds(ob)
    distance=0.0 if lo<=price<=hi else min(abs(price-lo),abs(price-hi))
    context.update({"nearest_ob_type":kind,"nearest_ob_bias":ob.bias,"nearest_ob_low":lo,
                    "nearest_ob_high":hi,"nearest_ob_distance":distance})
    return True


def retry_btc_nearest_ob(context):
    """Retry BTC's 15m all-box lookup up to three times for reporting only."""
    if not context or context.get("nearest_ob_bias") is not None:
        return bool(context and context.get("nearest_ob_bias") is not None)
    symbol=context.get("symbol")
    if not symbol: return False
    for attempt in range(1,BTC_OB_RETRY_ATTEMPTS+1):
        if attempt>1: time.sleep(BTC_OB_RETRY_DELAY_SECONDS)
        try:
            candles=fetch_candles(symbol); boxes=build_all_smc_boxes(candles)
            if update_btc_nearest_ob_context(context,candles,boxes):
                LOG.info("BTC nearest 15m box found on retry %d/%d",attempt,BTC_OB_RETRY_ATTEMPTS)
                return True
            LOG.info("BTC nearest 15m box not found on retry %d/%d",attempt,BTC_OB_RETRY_ATTEMPTS)
        except Exception as e:
            LOG.warning("BTC nearest 15m box retry %d/%d failed: %s",attempt,BTC_OB_RETRY_ATTEMPTS,e)
    return False


def ob_touched_by_six_candles(ob,candles):
    start=max(0,len(candles)-6)
    lo,hi=ob_price_bounds(ob)
    return any(c.high>=lo and c.low<=hi for c in candles[start:])


def smc_direction_and_ob(blocks,candles):
    """Reject opposing touched box colors; otherwise use nearest touched box.

    The selected box must be touched in the six-bar window and the latest
    closed candle must finish above a bullish box or below a bearish box.
    """
    if len(candles)<6: return None,None,{1:[],-1:[]}
    touched_list=touched_boxes_by_six_candles(blocks,candles)
    touched={1:[], -1:[]}
    for kind,ob,hits in touched_list: touched[ob.bias].append((kind,ob))
    if touched[1] and touched[-1]: return None,None,touched
    direction=1 if touched[1] else (-1 if touched[-1] else 0)
    if not direction: return None,None,touched
    price=candles[-1].close
    candidates=[]
    for kind,ob in touched[direction]:
        lo,hi=ob_price_bounds(ob)
        if (direction==1 and price>hi) or (direction==-1 and price<lo):
            distance=0.0 if lo<=price<=hi else min(abs(price-lo),abs(price-hi))
            candidates.append((distance,kind,ob))
    if not candidates: return None,None,touched
    _,_,chosen=min(candidates,key=lambda x:(x[0],-x[2].created_index))
    return ("BUY" if direction==1 else "SELL"),chosen,touched



def ticker_map():
    rows=get_json(TICKERS).get("tickers",[]); out={}
    for r in rows:
        sym=str(r.get("symbol","")).upper()
        try:
            if r.get("change24h") is not None: ch=float(r["change24h"])
            elif r.get("last") is not None and r.get("open24h") is not None: ch=(float(r["last"])/float(r["open24h"])-1)*100
            else: ch=None
        except (TypeError,ValueError,ZeroDivisionError): ch=None
        if sym: out[sym]=ch
    return out


def change_1h(c):
    if len(c)<5:return None
    w=c[-5:]
    if any(w[i].time-w[i-1].time!=INTERVAL for i in range(1,5)):return None
    return (w[-1].close/w[0].close-1)*100 if w[0].close else None


def fmt(v): return "N/A" if v is None else f"{v:+.2f}%"


def load_state():
    try:
        d=json.loads(STATE_PATH.read_text(encoding="utf-8"));return d if isinstance(d,dict) else {}
    except Exception:return {}


def save_state(d):
    tmp=STATE_PATH.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2),encoding="utf-8");tmp.replace(STATE_PATH)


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



# LuxAlgo SMC standard-theme palette.
# Colors follow the Internal/Swing bullish and bearish box display settings.
SMC_COLORS = {
    ("internal", 1): "#3179F5", ("internal", -1): "#F77C80",
    ("swing", 1): "#1848CC", ("swing", -1): "#B22833",
    ("fvg", 1): "#00FF68", ("fvg", -1): "#FF0008",
}


def render_symbol_charts(symbol, candles, output_dir, tv_ratings=None):
    """Render the last 50 closed 15m candles with active SMC boxes, then actual TV All."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if len(candles)<220:
        raise RuntimeError(f"{symbol}: insufficient candles for chart indicators")
    boxes=build_all_smc_boxes(candles)
    start=len(candles)-50
    view=candles[start:]
    xs=list(range(50))

    fig,ax=plt.subplots(figsize=(15,7),dpi=150)
    fig.patch.set_facecolor("#111827"); ax.set_facecolor("#111827")
    for x,bar in zip(xs,view):
        col="#26A69A" if bar.close>=bar.open else "#EF5350"
        ax.vlines(x,bar.low,bar.high,color=col,linewidth=1.0,zorder=3)
        body_low=min(bar.open,bar.close)
        body_h=max(abs(bar.close-bar.open),max(abs(bar.close),1.0)*0.000015)
        ax.add_patch(Rectangle((x-0.31,body_low),0.62,body_h,facecolor=col,edgecolor=col,linewidth=0.6,zorder=4))
    for kind,ob in boxes:
        lo,hi=ob_price_bounds(ob)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi<=lo:
            continue
        left=max(0,min(49,ob.source_index-start))
        col=SMC_COLORS.get((kind,ob.bias),"#9CA3AF")
        ax.add_patch(Rectangle((left-0.42,lo),49.84-(left-0.42),hi-lo,
                               facecolor=col,edgecolor=col,alpha=0.20,linewidth=0.9,zorder=1))
    lows=[b.low for b in view]; highs=[b.high for b in view]
    span=max(max(highs)-min(lows),max(highs)*0.001)
    ax.set_ylim(min(lows)-span*0.08,max(highs)+span*0.08)
    ax.set_xlim(-0.8,49.8)
    ax.set_title(f"{symbol} | 15m | Last 50 CLOSED candles | LuxAlgo Internal + Swing OB",color="white",fontsize=13)
    ax.set_ylabel("Price",color="#D1D5DB")
    ax.set_xticks(xs); ax.set_xticklabels([time.strftime("%m-%d %H:%M",time.gmtime(b.time/1000)) for b in view],rotation=55,ha="right",fontsize=6,color="#D1D5DB")
    ax.tick_params(axis="y",colors="#D1D5DB",labelsize=8); ax.grid(True,color="#374151",alpha=0.5,linewidth=0.5)
    for spine in ax.spines.values(): spine.set_color("#4B5563")
    fig.tight_layout()
    price_path=os.path.join(output_dir,f"{symbol.replace('/','_')}_15m_smc.png")
    fig.savefig(price_path,facecolor=fig.get_facecolor(),bbox_inches="tight"); plt.close(fig)

    rating=(tv_ratings or {}).get("15m")
    fig,ax=plt.subplots(figsize=(9,5),dpi=150)
    fig.patch.set_facecolor("#111827"); ax.set_facecolor("#111827")
    ax.axhline(0,color="#D1D5DB",linewidth=0.9)
    ax.axhline(0.5,color="#6B7280",linewidth=0.7,linestyle="--",label="Strong Buy threshold +0.5")
    ax.axhline(-0.5,color="#6B7280",linewidth=0.7,linestyle="--",label="Strong Sell threshold -0.5")
    if isinstance(rating,(int,float)) and math.isfinite(float(rating)):
        value=float(rating)
        color="#008000" if value>0.5 else "#00C853" if value>0 else "#FF5252" if value>=-0.5 else "#B71C1C"
        ax.bar([0],[value],width=0.48,color=color,edgecolor=color)
        ax.text(0,value+(0.06 if value>=0 else -0.10),f"{value:+.3f}",ha="center",va="center",color="white",fontsize=13,fontweight="bold")
        subtitle="Latest TradingView screener snapshot; not a fabricated historical series"
    else:
        ax.text(0,0,"TradingView All unavailable",ha="center",va="center",color="white",fontsize=12)
        subtitle="No valid TradingView value returned for this contract"
    ax.set_xlim(-0.8,0.8); ax.set_ylim(-1.05,1.05)
    ax.set_xticks([0]); ax.set_xticklabels(["Recommend.All | 15m"],color="#D1D5DB")
    ax.set_ylabel("TradingView Technical Rating All",color="#D1D5DB")
    ax.set_title(f"{symbol} | TradingView Technical Ratings | All | 15m\n{subtitle}",color="white",fontsize=12)
    ax.tick_params(axis="y",colors="#D1D5DB"); ax.grid(True,axis="y",color="#374151",alpha=0.5,linewidth=0.5)
    ax.legend(loc="lower right",facecolor="#111827",edgecolor="#4B5563",labelcolor="white",fontsize=8)
    for spine in ax.spines.values(): spine.set_color("#4B5563")
    fig.tight_layout()
    rating_path=os.path.join(output_dir,f"{symbol.replace('/','_')}_15m_technical_ratings.png")
    fig.savefig(rating_path,facecolor=fig.get_facecolor(),bbox_inches="tight"); plt.close(fig)
    return price_path,rating_path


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


def telegram_report_with_charts(report, btc_symbol, signals, changes, tv_ratings=None):
    """Send BTC images, the complete report, then image pairs for other signals."""
    token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat=os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        LOG.warning("Telegram secrets missing; report follows\n%s", report)
        return False
    with tempfile.TemporaryDirectory(prefix="scanner10_charts_") as tmp:
        chart_cache={}
        def pair_for(symbol):
            if symbol not in chart_cache:
                bars=fetch_candles(symbol, TF, INTERVAL, CANDLE_LIMIT)
                chart_cache[symbol]=render_symbol_charts(symbol, bars, tmp, (tv_ratings or {}).get(symbol))
            return chart_cache[symbol]
        try:
            if btc_symbol:
                btc_pair=pair_for(btc_symbol)
                if not telegram_photo(btc_pair[0], f"BTC | {TF} chart | 50 closed candles | SMC boxes"):
                    return False
                if not telegram_photo(btc_pair[1], f"BTC | TradingView Technical Ratings All | {TF}"):
                    return False

            # Send all report text in one ordered text phase before signal charts.
            if not telegram(report):
                return False

            for signal in signals:
                symbol=signal["symbol"]
                if symbol==btc_symbol:
                    # BTC's two reference images were already sent at the top.
                    continue
                pair=pair_for(symbol)
                direction=signal.get("direction", "SIGNAL")
                if not telegram_photo(pair[0], f"{symbol} | {direction} | {TF} price chart + active SMC boxes"):
                    return False
                if not telegram_photo(pair[1], f"{symbol} | {direction} | TradingView Technical Ratings All {TF}"):
                    return False
            return True
        except Exception as e:
            LOG.exception("Chart/report delivery failed: %s", e)
            return False


def ema_series(values, length):
    """TradingView ta.ema semantics: first source value seeds the EMA."""
    out=[None]*len(values)
    if not values or length<=0: return out
    alpha=2.0/(length+1.0); current=values[0]; out[0]=current
    for i in range(1,len(values)):
        current=alpha*values[i]+(1.0-alpha)*current; out[i]=current
    return out


def htf_bias_for_last_15m(last_15m, htf_bars):
    """Mirror Scanner 1's 4h request.security(close > EMA50, lookahead_off).

    Historical bars expose the last fully closed HTF candle. For the latest
    realtime confirmed 15m bar inside an unfinished 4h candle, TradingView
    exposes the developing 4h close/EMA; reproduce that value.
    """
    if len(htf_bars)<HTF_EMA_LEN:
        return None
    emas=ema_series([b.close for b in htf_bars], HTF_EMA_LEN)
    close_time=last_15m.time+INTERVAL
    current_htf_start=(close_time//HTF_INTERVAL)*HTF_INTERVAL
    if close_time==current_htf_start:
        # The 15m bar closes exactly at a 4h boundary: use the just-closed 4h bar.
        last=htf_bars[-1]
        if last.time+HTF_INTERVAL!=close_time:
            return None
        return 1 if last.close>emas[-1] else -1
    # Last completed 4h candle must precede the currently developing 4h candle.
    prev=htf_bars[-1]
    if prev.time+HTF_INTERVAL!=current_htf_start or emas[-1] is None:
        return None
    alpha=2.0/(HTF_EMA_LEN+1.0)
    developing_ema=alpha*last_15m.close+(1.0-alpha)*emas[-1]
    return 1 if last_15m.close>developing_ema else -1




def tradingview_ticker(symbol):
    """Return the exact TradingView Kraken Futures ticker for a Kraken contract."""
    s=str(symbol).upper().strip()
    if not s:
        return None
    # Kraken Futures is listed on TradingView under KRAKENFT. Preserve the
    # exchange's exact contract code (PF_/PI_/dated contract) without turning
    # a derivative into a spot-market symbol.
    return f"KRAKENFT:{s}"


def fetch_tradingview_ratings(symbols):
    """Fetch TradingView Technical Ratings All for 15m and 5m in batches."""
    mapping={}
    for sym in symbols:
        ticker=tradingview_ticker(sym)
        if ticker: mapping[ticker]=sym
    out={}
    tickers=list(mapping)
    for offset in range(0,len(tickers),80):
        batch=tickers[offset:offset+80]
        payload={"symbols":{"tickers":batch,"query":{"types":[]}},
                 "columns":["Recommend.All|15","Recommend.All|5"]}
        response=S.post(TV_SCAN,json=payload,timeout=15)
        response.raise_for_status()
        rows=response.json().get("data",[])
        for row in rows:
            ticker=row.get("s")
            symbol=mapping.get(ticker)
            vals=row.get("d",[])
            if symbol and len(vals)>=2 and all(isinstance(v,(int,float)) and math.isfinite(float(v)) for v in vals[:2]):
                out[symbol]={"15m":float(vals[0]),"5m":float(vals[1])}
    return out


def rating_direction(value, direction, timeframe):
    """15m gate requires Strong Buy/Sell; 5m final gate requires same-side rating."""
    if not isinstance(value,(int,float)) or not math.isfinite(float(value)):
        return False
    if timeframe=="15m":
        return value>0.5 if direction=="BUY" else value< -0.5
    return value>0.0 if direction=="BUY" else value<0.0


def macd_values(candles, fast=12, slow=26, signal=9):
    closes=[x.close for x in candles]
    if len(closes)<slow+signal+2:
        return None,None,None
    ef=ema_series(closes,fast); es=ema_series(closes,slow)
    line=[a-b for a,b in zip(ef,es)]
    sig=ema_series(line,signal)
    return line[-1],sig[-1],line[-1]-sig[-1]


def macd_agrees(candles,direction):
    line,sig,_=macd_values(candles)
    if line is None or sig is None: return False
    return line>sig if direction=="BUY" else line<sig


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
    """Directional fatigue display score (0-100), using RSI and price rotation only."""
    if direction not in ("BUY","SELL") or len(candles)<30:
        raise ValueError("Insufficient closed candles for fatigue calculation")
    rsi=rsi_last_closed(candles,14)
    if rsi is None: raise ValueError("RSI unavailable for fatigue calculation")
    if direction=="BUY":
        rsi_points=40 if rsi>=80 else 30 if rsi>=75 else 20 if rsi>=70 else 10 if rsi>=65 else 0
    else:
        rsi_points=40 if rsi<=20 else 30 if rsi<=25 else 20 if rsi<=30 else 10 if rsi<=35 else 0
    recent=candles[-7:]; closes=[x.close for x in recent]; last=recent[-1]
    sign=1 if direction=="BUY" else -1
    rotation=0
    counter=[(closes[i]-closes[i-1])*sign<0 for i in range(len(closes)-3,len(closes))]
    if len(counter)==3 and all(counter): rotation+=10
    elif len(counter)>=2 and all(counter[-2:]): rotation+=5
    prior=candles[-4:-1]
    if direction=="BUY" and last.close<min(x.low for x in prior): rotation+=10
    elif direction=="SELL" and last.close>max(x.high for x in prior): rotation+=10
    rng=max(last.high-last.low,1e-12)
    upper=last.high-max(last.open,last.close); lower=min(last.open,last.close)-last.low
    close_pos=(last.close-last.low)/rng
    if direction=="BUY" and upper/rng>=0.50 and close_pos<=0.40: rotation+=10
    elif direction=="SELL" and lower/rng>=0.50 and close_pos>=0.60: rotation+=10
    prior_move=sign*(candles[-4].close/candles[-7].close-1.0) if candles[-7].close else 0
    recent_move=sign*(candles[-1].close/candles[-4].close-1.0) if candles[-4].close else 0
    if prior_move>0 and recent_move<prior_move: rotation+=10
    # Reweight the remaining 80-point components to retain the 0-100 display scale.
    score=int(round(min(100,(rsi_points+rotation)*1.25)))
    return {"score":score,"rsi":round(float(rsi),2),"rsi_points":rsi_points,
            "rotation_points":rotation}

def evaluate_symbol(symbol, btc_symbol=None, tv_ratings=None, cooldowns=None, now_ms=None):
    candles=fetch_candles(symbol)
    htf_bias=None
    try:
        htf_candles=fetch_candles(symbol,HTF_TF,HTF_INTERVAL,HTF_CANDLE_LIMIT)
        htf_bias=htf_bias_for_last_15m(candles[-1],htf_candles)
    except Exception as e:
        LOG.warning("%s 4h HTF display data unavailable: %s",symbol,e)
    blocks=build_all_smc_boxes(candles)
    smc_direction,matched_ob,touched=smc_direction_and_ob(blocks,candles)
    is_btc=(symbol==btc_symbol) if btc_symbol else symbol.upper()=="PF_XBTUSD"
    btc_context=None
    if is_btc:
        btc_context={"symbol":symbol,"nearest_ob_type":None,"nearest_ob_bias":None,
                     "nearest_ob_low":None,"nearest_ob_high":None,"nearest_ob_distance":None,
                     "opposing_box_touches":[],"change1h":change_1h(candles),"htf_bias":htf_bias,
                     "has_signal":False,"candle_time":candles[-1].time}
        update_btc_nearest_ob_context(btc_context,candles,blocks)
    signal=None
    # A cooling-down symbol is not eligible to generate or queue a new signal.
    if cooldowns and now_ms is not None and int(cooldowns.get(symbol,0) or 0)>now_ms:
        return {"signal":None,"btc_context":btc_context}
    if smc_direction:
        ratings=(tv_ratings or {}).get(symbol,{})
        rating15=ratings.get("15m")
        macd_line,macd_signal,_=macd_values(candles)
        if rating_direction(rating15,smc_direction,"15m") and macd_agrees(candles,smc_direction):
            fatigue15=exhaustion_score(candles,smc_direction)
            try:
                candles_1h=fetch_candles(symbol,EXHAUSTION_TF,EXHAUSTION_INTERVAL,EXHAUSTION_CANDLE_LIMIT)
                fatigue1h=exhaustion_score(candles_1h,smc_direction)
            except Exception as e:
                LOG.warning("%s %s 1h fatigue display unavailable: %s",symbol,smc_direction,e)
                fatigue1h={"score":0,"rsi":None}
            signal={"symbol":symbol,"direction":smc_direction,"change1h":change_1h(candles),
                    "htf_bias":htf_bias,"ob_bias":matched_ob.bias,
                    "ob_type":next((kind for kind,ob in blocks if ob is matched_ob),"unknown"),
                    "candle_time":candles[-1].time,"technical_rating_15m":rating15,
                    "macd":macd_line,"macd_signal":macd_signal,
                    "rsi_15m":fatigue15.get("rsi"),"rsi_1h":fatigue1h.get("rsi"),
                    "exhaustion_15m":fatigue15["score"],"exhaustion_1h":fatigue1h["score"]}
            if btc_context is not None: btc_context["has_signal"]=True
    return {"signal":signal,"btc_context":btc_context}


def bias_label(value):
    if value==1:return "🟢 BULLISH"
    if value==-1:return "🔴 BEARISH"
    return "⚪ N/A"


def ob_color_label(value):
    if value==1:return "🟢 GREEN/BLUE (BULLISH)"
    if value==-1:return "🔴 RED (BEARISH)"
    return "⚪ NO ACTIVE VALID BOX"


def fmt_price(value):
    return "N/A" if value is None else f"{value:.8g}"


def make_report(results, changes, btc_context=None, scan_number=None):
    buys=[x for x in results if x["direction"]=="BUY"]
    sells=[x for x in results if x["direction"]=="SELL"]
    buys.sort(key=lambda x:(changes.get(x["symbol"]) is None, -(changes.get(x["symbol"]) or 0)))
    sells.sort(key=lambda x:(changes.get(x["symbol"]) is None, changes.get(x["symbol"]) or 0))
    btc_signal=bool((btc_context or {}).get("has_signal")) or any(x["symbol"]==(btc_context or {}).get("symbol") for x in results)
    lines=[]
    if scan_number is not None:
        lines.extend([f"🔵 <b>SCAN #{int(scan_number)}</b>","━━━━━━━━━━━━━━━━━━━━"])
    lines.append(f"{VERSION} | Kraken Futures | SMC 15m + Technical Ratings All 15m + MACD 15m + Final Technical Ratings All 5m")
    if btc_context:
        ob_text=ob_color_label(btc_context.get("nearest_ob_bias"))
        if btc_context.get("nearest_ob_low") is not None:
            ob_text=(f"{btc_context.get('nearest_ob_type','box').upper()} | {ob_text}"
                     f" | Zone [{fmt_price(btc_context.get('nearest_ob_low'))}, {fmt_price(btc_context.get('nearest_ob_high'))}]"
                     f" | Distance {fmt_price(btc_context.get('nearest_ob_distance'))}")
        else: ob_text += " | Zone N/A"
        opposing=btc_context.get("opposing_box_touches") or []
        if btc_signal:
            lines.append(f"BTC NEAREST 15m BOX | {ob_text}")
        else:
            lines.append(f"BTC STATUS | Nearest valid 15m box: {ob_text}"
                         f" | 24h {fmt(changes.get(btc_context['symbol']))}"
                         f" | 1h {fmt(btc_context.get('change1h'))}"
                         f" | HTF 4h: {bias_label(btc_context.get('htf_bias'))}")
        if opposing:
            lines.append("BTC SIX-CANDLE OPPOSING BOX CONTACTS:")
            for item in opposing:
                label="BULLISH/BLUE" if item['bias']==1 else "BEARISH/RED"
                hit_ids=", ".join(str(x['index']) for x in item['candles'])
                lines.append(f"- {item['type'].upper()} {label} | Zone [{fmt_price(item['low'])}, {fmt_price(item['high'])}] | touched candle indexes: {hit_ids}")
            lines.append("BTC LATEST SIX CLOSED 15m CANDLES (OHLC):")
            for bar in btc_context.get("last_six_candles",[]):
                lines.append(f"- #{bar['index']} | O {fmt_price(bar['open'])} H {fmt_price(bar['high'])} L {fmt_price(bar['low'])} C {fmt_price(bar['close'])}")
    lines.append(f"Confirmed signals: {len(results)} | BUY: {len(buys)} | SELL: {len(sells)}")
    btc_rows=[x for x in results if btc_context and x["symbol"]==btc_context.get("symbol")]
    for x in btc_rows:
        lines.append("")
        lines.append(f"{'🟢' if x['direction']=='BUY' else '🔴'} BTC SIGNAL")
        lines.append(
            f"{'🟢' if x['direction']=='BUY' else '🔴'} {x['symbol']}"
            f" | 24h {fmt(changes.get(x['symbol']))}"
            f" | 1h {fmt(x['change1h'])}"
            f" | HTF 4h: {bias_label(x.get('htf_bias'))}"
            f" | 15m Exhaustion: {int(x.get('exhaustion_15m',0))}/100"
            f" | 1h Exhaustion: {int(x.get('exhaustion_1h',0))}/100"
            f" | RSI 15m: {'N/A' if x.get('rsi_15m') is None else format(float(x.get('rsi_15m')), '.2f')}"
            f" | RSI 1h: {'N/A' if x.get('rsi_1h') is None else format(float(x.get('rsi_1h')), '.2f')}"
            f" | TV All 15m: {float(x.get('technical_rating_15m',0)):+.3f}"
            f" | TV All 5m: {float(x.get('technical_rating_5m',0)):+.3f}"
            f" | MACD: {float(x.get('macd',0)):.6g}/{float(x.get('macd_signal',0)):.6g}"
        )
    remaining=[x for x in results if not (btc_context and x["symbol"]==btc_context.get("symbol"))]
    for direction in ("BUY", "SELL"):
        items=[x for x in remaining if x["direction"]==direction]
        items.sort(key=lambda x:(changes.get(x["symbol"]) is None,
                                 -(changes.get(x["symbol"]) or 0) if direction=="BUY" else (changes.get(x["symbol"]) or 0)))
        if not items: continue
        lines.append("")
        lines.append(f"{'🟢' if direction=='BUY' else '🔴'} {direction} ({len(items)})")
        for x in items:
            lines.append(
                f"{'🟢' if direction=='BUY' else '🔴'} {x['symbol']}"
                f" | 24h {fmt(changes.get(x['symbol']))}"
                f" | 1h {fmt(x['change1h'])}"
                f" | HTF 4h: {bias_label(x.get('htf_bias'))}"
                f" | 15m Exhaustion: {int(x.get('exhaustion_15m',0))}/100"
                f" | 1h Exhaustion: {int(x.get('exhaustion_1h',0))}/100"
                f" | RSI 15m: {'N/A' if x.get('rsi_15m') is None else format(float(x.get('rsi_15m')), '.2f')}"
                f" | RSI 1h: {'N/A' if x.get('rsi_1h') is None else format(float(x.get('rsi_1h')), '.2f')}"
                f" | TV All 15m: {float(x.get('technical_rating_15m',0)):+.3f}"
                f" | TV All 5m: {float(x.get('technical_rating_5m',0)):+.3f}"
                f" | MACD: {float(x.get('macd',0)):.6g}/{float(x.get('macd_signal',0)):.6g}"
            )
    if scan_number is not None:
        lines.append("━━━━━━━━━━━━━━━━━━━━")
    return "\n".join(lines)


def find_btc_symbol(symbols):
    """Prefer Kraken's BTC perpetual contract, then its inverse BTC contract."""
    for candidate in ("PF_XBTUSD", "PI_XBTUSD"):
        if candidate in symbols:
            return candidate
    candidates=[x for x in symbols if "XBT" in x or "BTC" in x]
    return sorted(candidates)[0] if candidates else None


def run_once():
    symbols=get_instruments()
    if not symbols: raise RuntimeError("Kraken returned no tradable Futures symbols")
    btc_symbol=find_btc_symbol(symbols)
    LOG.info("Scanner 10.3: scanning %d Kraken Futures symbols on closed 15m bars; BTC=%s",len(symbols),btc_symbol)
    state=load_state()
    scanner_state=state.get(STATE_KEY,{})
    if not isinstance(scanner_state,dict): scanner_state={}
    pending=scanner_state.get("_pending_final_5m",{})
    cooldowns=scanner_state.get("_cooldowns_until",{})
    if not isinstance(pending,dict): pending={}
    if not isinstance(cooldowns,dict): cooldowns={}
    now_ms=int(time.time()*1000)
    for sym,expiry in list(cooldowns.items()):
        try:
            if int(expiry)<=now_ms: cooldowns.pop(sym,None)
        except (TypeError,ValueError): cooldowns.pop(sym,None)
    try:
        tv_ratings=fetch_tradingview_ratings(symbols)
    except Exception as e:
        LOG.error("TradingView Technical Ratings fetch failed; suppressing this scan: %s",e)
        return 0
    results=[]; failures=[]; btc_context=None
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs={pool.submit(evaluate_symbol,s,btc_symbol,tv_ratings,cooldowns,now_ms):s for s in symbols}
        for f in as_completed(futs):
            sym=futs[f]
            try:
                item=f.result()
                if item.get("btc_context") is not None: btc_context=item["btc_context"]
                if item.get("signal") is not None: results.append(item["signal"])
            except Exception as e:
                failures.append((sym,str(e))); LOG.warning("%s skipped: %s",sym,e)
    if len(failures)>max(3,int(len(symbols)*0.10)):
        raise RuntimeError(f"Market scan incomplete: {len(failures)}/{len(symbols)} symbols failed; suppressing report")

    # If BTC itself failed during the parallel scan, retain a minimal reporting
    # context so the dedicated post-report OB retries can still run.
    if btc_symbol and btc_context is None:
        btc_context={
            "symbol":btc_symbol,
            "nearest_ob_type":None,
            "nearest_ob_bias":None,
            "nearest_ob_low":None,
            "nearest_ob_high":None,
            "nearest_ob_distance":None,
            "opposing_box_touches":[],
            "change1h":None,
            "htf_bias":None,
            "has_signal":False,
            "candle_time":None,
        }

    changes=ticker_map()
    # Every repeated qualifying initial signal resets the 30-minute window,
    # even when it is the same still-closed 15m signal candle.
    for signal in results:
        register_pending_signal(pending,signal,cooldowns,now_ms)

    # Expire windows before checking 5m data so stale pending items cannot
    # become confirmed retroactively.
    for sym,item in list(pending.items()):
        if not isinstance(item,dict):
            pending.pop(sym,None)
        elif not item.get("confirmed_at") and now_ms>=int(item.get("expires_at",0) or 0):
            LOG.info("%s %s pending signal expired without final 5m confirmation",sym,item.get("direction"))
            pending.pop(sym,None)

    # The 5m confirmation candle must be a closed candle after the initial 15m signal closes.
    check_symbols=[sym for sym,item in pending.items()
                   if isinstance(item,dict) and not item.get("confirmed_at")
                   and now_ms<int(item.get("expires_at",0) or 0)
                   and int(cooldowns.get(sym,0) or 0)<=now_ms]
    confirmed=[]
    final_ratings={}
    if check_symbols:
        try:
            final_ratings=fetch_tradingview_ratings(check_symbols)
        except Exception as e:
            LOG.warning("Fresh TradingView final-rating fetch failed; no 5m confirmations this cycle: %s",e)
            final_ratings={}
    with ThreadPoolExecutor(max_workers=max(2,min(WORKERS,16))) as pool:
        futs={pool.submit(fetch_candles,sym,FINAL_TF,FINAL_INTERVAL,FINAL_CANDLE_LIMIT):sym
              for sym in check_symbols}
        for fut in as_completed(futs):
            sym=futs[fut]
            item=pending.get(sym)
            if not isinstance(item,dict):
                continue
            try:
                five_bars=fut.result()
                rating5=(final_ratings.get(sym) or {}).get("5m")
                signal_close_time=int(item.get("candle_time",0) or 0)+INTERVAL
                check_now=int(time.time()*1000)
                latest_closed_5m=bool(five_bars and five_bars[-1].time+FINAL_INTERVAL<=check_now
                                      and check_now-(five_bars[-1].time+FINAL_INTERVAL)<=FINAL_INTERVAL)
                has_post_signal_bar=bool(five_bars and five_bars[-1].time>=signal_close_time)
                if latest_closed_5m and has_post_signal_bar and rating_direction(rating5,item.get("direction"),"5m"):
                    item["confirmed_at"]=int(time.time()*1000)
                    item["final_5m_rating"]=rating5
                    if isinstance(item.get("signal"),dict):
                        item["signal"]["technical_rating_5m"]=rating5
                    LOG.info("%s %s passed final 5m Technical Ratings All confirmation (%+.3f)",sym,item["direction"],rating5)
            except Exception as e:
                LOG.warning("%s final 5m confirmation unavailable: %s",sym,e)

    for sym,item in pending.items():
        if isinstance(item,dict) and item.get("confirmed_at"):
            signal=item.get("signal")
            if isinstance(signal,dict):
                # Refresh ticker-derived 24h change at report time; retain the
                # original 15m-derived 1h change and upstream signal metadata.
                confirmed.append(signal)

    scanner_state["_pending_final_5m"]=pending
    scanner_state["_cooldowns_until"]=cooldowns
    state[STATE_KEY]=scanner_state
    # Persist pending windows before attempting Telegram so a restart cannot
    # erase an active 30-minute confirmation window.
    try: save_state(state)
    except Exception: LOG.exception("Could not save pending/cooldown state")

    # BTC context is a status report only when the initial BTC engine has no
    # qualifying signal. A pending BTC signal is intentionally not announced.
    status_only=bool(btc_context and not btc_context.get("has_signal"))
    if not confirmed and not status_only:
        LOG.info("No final 5m-confirmed signals and no BTC status report is due")
        if failures: LOG.warning("Partial scan: %d symbols skipped",len(failures))
        return 0

    # Filter any symbol that entered cooldown after pending state was created.
    fresh=[x for x in confirmed if int(cooldowns.get(x["symbol"],0) or 0)<=now_ms]
    if not fresh and not status_only:
        LOG.info("All confirmed signals are currently in cooldown")
        return 0
    # Prepare the signal report first. If BTC's nearest active 15m OB was not
    # available in the initial scan, retry its discovery up to three times
    # before sending. This lookup is reporting-only and cannot affect signals.
    tehran_day=datetime.now(ZoneInfo("Asia/Tehran")).date().isoformat()
    previous_day=scanner_state.get("_daily_report_date")
    previous_count=int(scanner_state.get("_daily_report_count",0) or 0) if previous_day==tehran_day else 0
    scan_number=previous_count+1
    report=make_report(fresh,changes,btc_context,scan_number)
    if btc_context and btc_context.get("nearest_ob_bias") is None:
        retry_btc_nearest_ob(btc_context)
        report=make_report(fresh,changes,btc_context,scan_number)
    report_btc_symbol=(btc_context or {}).get("symbol")
    btc_chart_rows=[x for x in fresh if report_btc_symbol and x["symbol"]==report_btc_symbol]
    other_chart_rows=[x for x in fresh if not (report_btc_symbol and x["symbol"]==report_btc_symbol)]
    chart_rows=list(btc_chart_rows)
    for direction in ("BUY", "SELL"):
        group=[x for x in other_chart_rows if x["direction"]==direction]
        group.sort(key=lambda x:(changes.get(x["symbol"]) is None,
                                 -(changes.get(x["symbol"]) or 0) if direction=="BUY" else (changes.get(x["symbol"]) or 0)))
        chart_rows.extend(group)
    if not telegram_report_with_charts(report, report_btc_symbol, chart_rows, changes, tv_ratings):
        LOG.error("Report/chart delivery not confirmed; one-hour cooldown was not started")
        return 0

    # Advance the daily report number only after the complete report/chart delivery succeeds.
    scanner_state["_daily_report_date"]=tehran_day
    scanner_state["_daily_report_count"]=scan_number

    # Start the 60-minute per-symbol cooldown only after successful delivery.
    sent_at=int(time.time()*1000)
    for x in fresh:
        sym=x["symbol"]
        cooldowns[sym]=sent_at+FINAL_COOLDOWN_MS
        pending.pop(sym,None)
        scanner_state[f"{sym}:{x['direction']}"]=x["candle_time"]
    scanner_state["_pending_final_5m"]=pending
    scanner_state["_cooldowns_until"]=cooldowns
    state[STATE_KEY]=scanner_state
    try: save_state(state)
    except Exception: LOG.exception("Could not save post-delivery cooldown state")
    if failures: LOG.warning("Partial scan: %d symbols skipped",len(failures))
    return 0


def self_test():
    # TradingView must query Kraken Futures, never a spot alias.
    assert tradingview_ticker("PF_XBTUSD")=="KRAKENFT:PF_XBTUSD"
    assert tradingview_ticker("PI_ETHUSD")=="KRAKENFT:PI_ETHUSD"
    # Directional TradingView All thresholds.
    assert rating_direction(0.72,"BUY","15m")
    assert not rating_direction(0.50,"BUY","15m")
    assert rating_direction(-0.71,"SELL","15m")
    assert rating_direction(0.12,"BUY","5m")
    assert not rating_direction(0.0,"BUY","5m")
    assert rating_direction(-0.10,"SELL","5m")
    # MACD is directional only; no crossover is required.
    bars=[Candle(i*INTERVAL,100+i,101+i,99+i,100+i) for i in range(260)]
    assert macd_agrees(bars,"BUY")
    assert not macd_agrees(bars,"SELL")
    # OB touch includes the six-bar window irrespective of creation timestamp.
    bars2=[Candle(i*INTERVAL,11,12,9,11) for i in range(5)]+[Candle(5*INTERVAL,12,13,10.5,12.5)]
    bull=OrderBlock(10,9,1,99,1)
    assert touched_boxes_by_six_candles([("internal",bull)],bars2)
    assert smc_direction_and_ob([("internal",OrderBlock(10,9,1,0,1))],bars2)[0]=="BUY"
    assert SMC_FVG_ENABLED is False and SMC_OB_DISPLAY_COUNT==5
    # Cooldown is applied before pending registration.
    pending={}
    assert not register_pending_signal(pending,{"symbol":"PF_TESTUSD","direction":"BUY","candle_time":100},{"PF_TESTUSD":99999},1000)
    assert register_pending_signal(pending,{"symbol":"PF_TESTUSD","direction":"BUY","candle_time":100},{},1000)
    expiry=pending["PF_TESTUSD"]["expires_at"]
    assert expiry==1000+FINAL_PENDING_MS
    # Repeated qualifying signal on the same closed candle resets the timer.
    assert register_pending_signal(pending,{"symbol":"PF_TESTUSD","direction":"BUY","candle_time":100},{},2000)
    assert pending["PF_TESTUSD"]["started_at"]==2000
    assert pending["PF_TESTUSD"]["expires_at"]==2000+FINAL_PENDING_MS
    # A confirmed candidate cannot be reset.
    pending["PF_TESTUSD"]["confirmed_at"]=2500
    assert not register_pending_signal(pending,{"symbol":"PF_TESTUSD","direction":"BUY","candle_time":100},{},3000)
    print("Scanner 10.3 self-tests passed")


def run():
    """Run continuously, starting a fresh full-market scan every two minutes."""
    while True:
        started=time.monotonic()
        try:
            run_once()
        except KeyboardInterrupt:
            LOG.info("Scanner 10.3 stopped by user")
            raise
        except Exception:
            LOG.exception("Scanner 10.3 scan cycle failed")
        elapsed=time.monotonic()-started
        time.sleep(max(1.0,SCAN_INTERVAL_SECONDS-elapsed))


if __name__=="__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        run()
