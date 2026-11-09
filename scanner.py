#!/usr/bin/env python3
"""Scanner 6 - Kraken Futures, 15m B-Xtrender Color + LuxAlgo SMC confirmation."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

BASE = "https://futures.kraken.com"
CHARTS = f"{BASE}/api/charts/v1"
INSTRUMENTS_URL = f"{BASE}/derivatives/api/v3/instruments"
TICKERS_URL = f"{BASE}/derivatives/api/v3/tickers"

INTERVAL_MS = 15 * 60 * 1000
CANDLE_LIMIT = 500
MAX_CANDLE_AGE_MS = INTERVAL_MS
STATE_PATH = Path("state.json")
STATE_KEY = "last_scanner6_signal_candle_by_symbol"

# Original B-Xtrender @Puppytherapy defaults.
SHORT_L1, SHORT_L2, SHORT_L3 = 5, 20, 15
LONG_L1, LONG_L2 = 20, 15
T3_LENGTH = 5
T3_B = 0.7

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner6")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner6/1.0", "Accept": "application/json"})


@dataclass
class Candle:
    time: int  # candle open time, milliseconds
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def request_json(url: str, params: dict | None = None, attempts: int = 4) -> dict:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=25)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and payload.get("result") == "error":
                raise RuntimeError(str(payload))
            return payload
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"Request failed: {url}: {last_error}")


def get_instruments() -> list[dict]:
    payload = request_json(INSTRUMENTS_URL)
    instruments = payload.get("instruments", [])
    tradable = []
    for item in instruments:
        if not item.get("tradeable", False):
            continue
        symbol = str(item.get("symbol", ""))
        typ = str(item.get("type", "")).lower()
        if not symbol or typ not in ("futures_inverse", "futures_vanilla", "flexible_futures"):
            continue
        if item.get("suspended") is True:
            continue
        tradable.append(item)
    if not tradable:
        raise RuntimeError("Kraken returned no tradable futures instruments; API schema or market status may have changed.")
    return tradable


def get_tickers() -> dict[str, dict]:
    payload = request_json(TICKERS_URL)
    rows = payload.get("tickers", [])
    return {str(row.get("symbol", "")).upper(): row for row in rows if row.get("symbol")}


def pick_btc_symbol(instruments: list[dict]) -> str:
    symbols = {str(x["symbol"]).upper() for x in instruments}
    for preferred in ("PF_XBTUSD", "PI_XBTUSD", "FI_XBTUSD", "FF_XBTUSD"):
        if preferred in symbols:
            return preferred
    candidates = [
        s for s in symbols
        if "XBT" in s and (s.startswith(("PF_", "PI_", "FI_", "FF_")))
    ]
    if not candidates:
        candidates = [s for s in symbols if "BTC" in s]
    if not candidates:
        raise RuntimeError("Could not identify a tradable BTC futures contract on Kraken.")
    return sorted(candidates)[0]


def fetch_candles(symbol: str) -> list[Candle]:
    url = f"{CHARTS}/trade/{symbol}/15m"
    payload = request_json(url, params={"count": CANDLE_LIMIT})
    rows = payload.get("candles", [])
    candles: list[Candle] = []
    for row in rows:
        try:
            candles.append(Candle(
                time=int(row["time"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row.get("volume", 0) or 0),
            ))
        except (KeyError, TypeError, ValueError):
            continue
    candles.sort(key=lambda c: c.time)
    now_ms = int(time.time() * 1000)
    candles = [c for c in candles if c.time + INTERVAL_MS <= now_ms]
    unique: dict[int, Candle] = {c.time: c for c in candles}
    return [unique[k] for k in sorted(unique)]


def candle_is_stale(candle: Candle, now_ms: int | None = None) -> bool:
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    closed_at = candle.time + INTERVAL_MS
    return now_ms - closed_at > MAX_CANDLE_AGE_MS or closed_at > now_ms


def ema(values: list[float], length: int) -> list[float]:
    """TradingView-style EMA, seeded from the first available source value."""
    if not values:
        return []
    alpha = 2.0 / (length + 1.0)
    out = [float(values[0])]
    for value in values[1:]:
        out.append(alpha * float(value) + (1.0 - alpha) * out[-1])
    return out


def ema_nullable(values: list[float | None], length: int) -> list[float | None]:
    if not values:
        return []
    alpha = 2.0 / (length + 1.0)
    out: list[float | None] = [None] * len(values)
    previous: float | None = None
    for i, value in enumerate(values):
        if value is None:
            continue
        previous = float(value) if previous is None else alpha * float(value) + (1.0 - alpha) * previous
        out[i] = previous
    return out


def rsi(values: list[float], length: int) -> list[float | None]:
    """Wilder RSI equivalent to Pine's rsi() for a fully populated source."""
    n = len(values)
    out: list[float | None] = [None] * n
    if n <= length:
        return out

    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        change = float(values[i]) - float(values[i - 1])
        gains[i] = max(change, 0.0)
        losses[i] = max(-change, 0.0)

    avg_gain = sum(gains[1:length + 1]) / length
    avg_loss = sum(losses[1:length + 1]) / length

    def rsi_value(gain: float, loss: float, previous: float | None) -> float | None:
        # Pine's rsi() applies fixnan() to the Wilder RSI result. If both
        # averages are zero, preserve the last valid value (or remain na).
        if loss == 0.0:
            if gain > 0.0:
                return 100.0
            return previous
        if gain == 0.0:
            return 0.0
        rs = gain / loss
        return 100.0 - 100.0 / (1.0 + rs)

    out[length] = rsi_value(avg_gain, avg_loss, None)
    for i in range(length + 1, n):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length
        out[i] = rsi_value(avg_gain, avg_loss, out[i - 1])
    return out


def t3(values: list[float | None], length: int = T3_LENGTH) -> list[float | None]:
    """Original B-Xtrender T3 function: six EMA stages, b=0.7."""
    stages: list[list[float | None]] = []
    current = list(values)
    for _ in range(6):
        current = ema_nullable(current, length)
        stages.append(current)

    b = T3_B
    c1 = -(b ** 3)
    c2 = 3 * (b ** 2) + 3 * (b ** 3)
    c3 = -6 * (b ** 2) - 3 * b - 3 * (b ** 3)
    c4 = 1 + 3 * b + (b ** 3) + 3 * (b ** 2)

    result: list[float | None] = []
    for i in range(len(values)):
        xe6, xe5, xe4, xe3 = (stages[j][i] for j in (5, 4, 3, 2))
        if any(value is None for value in (xe6, xe5, xe4, xe3)):
            result.append(None)
        else:
            result.append(
                c1 * float(xe6) + c2 * float(xe5)
                + c3 * float(xe4) + c4 * float(xe3)
            )
    return result


def bxt_color_values(candles: list[Candle]) -> list[float | None]:
    """Numeric T3 line values used by the B-Xtrender Color plot."""
    closes = [c.close for c in candles]
    if not closes:
        return []
    ema_fast = ema(closes, SHORT_L1)
    ema_slow = ema(closes, SHORT_L2)
    spread = [fast - slow for fast, slow in zip(ema_fast, ema_slow)]
    spread_rsi = rsi(spread, SHORT_L3)
    short_term = [None if value is None else value - 50.0 for value in spread_rsi]
    return t3(short_term)


def bxt_color_series_from_values(
    t3_values: list[float | None],
) -> list[str | None]:
    """Display colors of the T3 line from its one-bar slope."""
    colors: list[str | None] = [None] * len(t3_values)
    for i in range(1, len(t3_values)):
        if t3_values[i] is None or t3_values[i - 1] is None:
            continue
        colors[i] = "GREEN" if float(t3_values[i]) > float(t3_values[i - 1]) else "RED"
    return colors


def bxt_color_series(candles: list[Candle]) -> list[str | None]:
    """B-Xtrender Color line colors, retained for BTC display filtering."""
    return bxt_color_series_from_values(bxt_color_values(candles))


def bxt_color_alert(values: list[float | None]) -> str | None:
    """Find a local trough/peak in the last three CLOSED B-Xtrender Color values.

    Middle value below both neighbors -> BUY (local trough).
    Middle value above both neighbors -> SELL (local peak).
    Equality, missing values, and non-pivots produce no alert.
    """
    recent = values[-3:]
    if len(recent) != 3 or any(value is None for value in recent):
        return None
    left, middle, right = (float(value) for value in recent)
    if middle > left and middle > right:
        return "SELL"
    if middle < left and middle < right:
        return "BUY"
    return None


def _true_ranges(candles: list[Candle]) -> list[float]:
    out: list[float] = []
    previous_close: float | None = None
    for c in candles:
        tr = c.high - c.low if previous_close is None else max(
            c.high - c.low, abs(c.high - previous_close), abs(c.low - previous_close)
        )
        out.append(tr)
        previous_close = c.close
    return out


def _rma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    current = sum(values[:length]) / length
    out[length - 1] = current
    for i in range(length, len(values)):
        current = (current * (length - 1) + values[i]) / length
        out[i] = current
    return out


def smc_active_zones(candles: list[Candle]) -> dict[str, list[tuple[float, float]]]:
    """Reproduce LuxAlgo SMC default structure/OB/FVG calculations.

    Internal and swing OBs are both included (five most-recent visible zones
    from each set, matching the script's default box counts). FVGs use the
    script's auto-threshold formula on the scanner's 15m timeframe.
    Active zones are retained until the original SMC mitigation rule removes
    them. Returned tuples are (bottom, top).
    """
    n = len(candles)
    empty = {"bullish": [], "bearish": []}
    if n < 205:
        return empty

    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes = [c.close for c in candles]
    trs = _true_ranges(candles)
    atr200 = _rma(trs, 200)
    parsed_highs: list[float] = []
    parsed_lows: list[float] = []
    for i, c in enumerate(candles):
        vol = atr200[i]
        high_vol = vol is not None and (c.high - c.low) >= 2.0 * vol
        parsed_highs.append(c.low if high_vol else c.high)
        parsed_lows.append(c.high if high_vol else c.low)

    # Each pivot tracker: current level, crossed flag, pivot candle index.
    trackers = {
        ("internal", "high"): {"level": None, "crossed": False, "index": None},
        ("internal", "low"): {"level": None, "crossed": False, "index": None},
        ("swing", "high"): {"level": None, "crossed": False, "index": None},
        ("swing", "low"): {"level": None, "crossed": False, "index": None},
    }
    legs = {"internal": 0, "swing": 0}
    order_blocks: dict[str, list[tuple[float, float]]] = {
        "internal_bullish": [], "internal_bearish": [],
        "swing_bullish": [], "swing_bearish": [],
    }
    # SMC FVG state: (top, bottom, bias); bias is bullish/bearish.
    fvgs: list[tuple[float, float, str]] = []
    abs_delta_cum = 0.0

    def update_structure(i: int, size: int, kind: str) -> None:
        if i < size:
            return
        pivot_idx = i - size
        window_start = i - size + 1
        new_leg = legs[kind]
        if highs[pivot_idx] > max(highs[window_start:i + 1]):
            new_leg = 0  # BEARISH_LEG
        elif lows[pivot_idx] < min(lows[window_start:i + 1]):
            new_leg = 1  # BULLISH_LEG
        if new_leg == legs[kind]:
            return
        previous_leg = legs[kind]
        legs[kind] = new_leg
        if previous_leg == 1 and new_leg == 0:
            tracker = trackers[(kind, "high")]
            tracker.update(level=highs[pivot_idx], crossed=False, index=pivot_idx)
        elif previous_leg == 0 and new_leg == 1:
            tracker = trackers[(kind, "low")]
            tracker.update(level=lows[pivot_idx], crossed=False, index=pivot_idx)

    for i, c in enumerate(candles):
        # Pine execution order: identify pivots, detect structure breaks/store OB,
        # mitigate OBs, then delete/create FVGs.
        update_structure(i, 50, "swing")
        update_structure(i, 5, "internal")

        for kind in ("internal", "swing"):
            high_tracker = trackers[(kind, "high")]
            level = high_tracker["level"]
            if level is not None and not high_tracker["crossed"]:
                prev_close = closes[i - 1] if i > 0 else None
                if prev_close is not None and prev_close <= level < c.close:
                    high_tracker["crossed"] = True
                    pivot_idx = int(high_tracker["index"])
                    # Pine array.slice(start, end) excludes the current bar.
                    if kind != "internal" or trackers[("internal", "high")]["level"] != trackers[("swing", "high")]["level"]:
                        segment = parsed_lows[pivot_idx:i]
                        if segment:
                            chosen = pivot_idx + segment.index(min(segment))
                            key = f"{kind}_bullish"
                            order_blocks[key].insert(0, (parsed_lows[chosen], parsed_highs[chosen]))
                            order_blocks[key] = order_blocks[key][:100]

            low_tracker = trackers[(kind, "low")]
            level = low_tracker["level"]
            if level is not None and not low_tracker["crossed"]:
                prev_close = closes[i - 1] if i > 0 else None
                if prev_close is not None and prev_close >= level > c.close:
                    low_tracker["crossed"] = True
                    pivot_idx = int(low_tracker["index"])
                    if kind != "internal" or trackers[("internal", "low")]["level"] != trackers[("swing", "low")]["level"]:
                        segment = parsed_highs[pivot_idx:i]
                        if segment:
                            chosen = pivot_idx + segment.index(max(segment))
                            key = f"{kind}_bearish"
                            order_blocks[key].insert(0, (parsed_lows[chosen], parsed_highs[chosen]))
                            order_blocks[key] = order_blocks[key][:100]

        # Original SMC mitigation: bullish OB removed when low < OB bottom;
        # bearish OB removed when high > OB top. Apply to both OB families.
        for key in ("internal_bullish", "swing_bullish"):
            order_blocks[key] = [z for z in order_blocks[key] if not (c.low < z[0])]
        for key in ("internal_bearish", "swing_bearish"):
            order_blocks[key] = [z for z in order_blocks[key] if not (c.high > z[1])]

        # FVG deletion happens before new FVG creation on this bar.
        kept_fvgs = []
        for top, bottom, bias in fvgs:
            invalid = (c.low < bottom) if bias == "bullish" else (c.high > top)
            if not invalid:
                kept_fvgs.append((top, bottom, bias))
        fvgs = kept_fvgs

        # Pine's request.security(..., [close[1], open[1], high[0], low[0],
        # high[2], low[2]]) on the chart timeframe (input timeframe='').
        if i >= 1:
            last_close, last_open = candles[i - 1].close, candles[i - 1].open
            delta = (last_close - last_open) / (last_open * 100.0) if last_open else 0.0
            abs_delta_cum += abs(delta)
            threshold = (abs_delta_cum / i) * 2.0
            if i >= 2:
                current_high, current_low = c.high, c.low
                last2_high, last2_low = candles[i - 2].high, candles[i - 2].low
                bullish_gap = current_low > last2_high and last_close > last2_high and delta > threshold
                bearish_gap = current_high < last2_low and last_close < last2_low and -delta > threshold
                if bullish_gap:
                    fvgs.insert(0, (current_low, last2_high, "bullish"))
                if bearish_gap:
                    fvgs.insert(0, (current_high, last2_low, "bearish"))

    # Latest five boxes from each OB family, as in the Pine display defaults.
    bullish_ob = order_blocks["internal_bullish"][:5] + order_blocks["swing_bullish"][:5]
    bearish_ob = order_blocks["internal_bearish"][:5] + order_blocks["swing_bearish"][:5]
    bullish_fvg = [(min(bottom, top), max(bottom, top)) for top, bottom, bias in fvgs if bias == "bullish"]
    bearish_fvg = [(min(bottom, top), max(bottom, top)) for top, bottom, bias in fvgs if bias == "bearish"]
    return {
        "bullish": bullish_ob + bullish_fvg,
        "bearish": bearish_ob + bearish_fvg,
    }


def candle_touches_zones(candle: Candle, zones: list[tuple[float, float]]) -> bool:
    return any(candle.high >= min(bottom, top) and candle.low <= max(bottom, top) for bottom, top in zones)


def smc_confirmation(candles: list[Candle], direction: str) -> bool:
    """At least one of the last six closed candles overlaps a same-side active SMC box."""
    if len(candles) < 6:
        return False
    zones = smc_active_zones(candles)
    side = "bullish" if direction == "BUY" else "bearish"
    return any(candle_touches_zones(c, zones[side]) for c in candles[-6:])


def analyze_market(symbol: str, require_smc: bool = True) -> tuple[str, dict]:
    """Analyze one contract; SMC confirmation is optional for the BTC leader."""
    try:
        candles = fetch_candles(symbol)
        color_values = bxt_color_values(candles)
        color_series = bxt_color_series_from_values(color_values)
        last_two_colors = color_series[-2:] if len(color_series) >= 2 else [None, None]

        base_data = {
            "latest_two_colors": last_two_colors,
            "latest_color": color_series[-1] if color_series else None,
            "color_window": color_series[-4:],
        }

        if len(candles) < 250:
            return symbol, {
                "reason": "insufficient_history",
                "candle_count": len(candles),
                "required_candles": 250,
                **base_data,
            }
        if candle_is_stale(candles[-1]):
            return symbol, {
                "reason": "stale_candles",
                "candle_time": candles[-1].time,
                **base_data,
            }

        direction = bxt_color_alert(color_values)
        if direction is None:
            return symbol, {"reason": "no_color_alert", **base_data}
        if require_smc and not smc_confirmation(candles, direction):
            return symbol, {
                "reason": "smc_not_confirmed",
                "alert_direction": direction,
                **base_data,
            }

        return symbol, {
            "reason": "signal",
            "direction": direction,
            "candle_time": candles[-1].time,
            "change1h": ticker_change_1h(candles),
            **base_data,
        }
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc)}

def ticker_change(ticker: dict | None) -> float | None:
    if not ticker:
        return None
    value = ticker.get("change24h")
    try:
        if value is not None:
            return float(value)
        last, open24 = ticker.get("last"), ticker.get("open24h")
        if last is not None and open24 not in (None, 0):
            return (float(last) / float(open24) - 1.0) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def ticker_change_1h(candles: list[Candle]) -> float | None:
    """Closed-candle 1h change: latest closed 15m close vs close four bars earlier."""
    if len(candles) < 5:
        return None
    reference = candles[-5].close
    latest = candles[-1].close
    if reference == 0:
        return None
    return (latest / reference - 1.0) * 100.0


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {STATE_KEY: {}, "schema_version": 6}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state.setdefault(STATE_KEY, {})
        state["schema_version"] = 6
        return state
    except Exception:
        LOG.exception("Could not read state.json; refusing to overwrite corrupted state.")
        raise


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def fmt_color(color: str | None) -> str:
    return color if color in ("GREEN", "RED") else "N/A"


def sort_buy_signals(items: list[dict]) -> list[dict]:
    return sorted(
        (item for item in items if item["direction"] == "BUY"),
        key=lambda item: (
            item["change24h"] is None,
            -(item["change24h"] if item["change24h"] is not None else 0.0),
        ),
    )


def sort_sell_signals(items: list[dict]) -> list[dict]:
    return sorted(
        (item for item in items if item["direction"] == "SELL"),
        key=lambda item: (
            item["change24h"] is None,
            item["change24h"] if item["change24h"] is not None else 0.0,
        ),
    )


def build_report_messages(
    btc_signal: dict | None,
    btc_latest_two_colors: list[str | None],
    alt_signals: list[dict],
    preferred_direction: str | None,
) -> list[str]:
    """Build the English report from the signals selected for display."""
    messages: list[str] = []

    if btc_signal is not None:
        dot = "🟢" if btc_signal["direction"] == "BUY" else "🔴"
        messages.append(
            f"{dot} {btc_signal['symbol']} | 24h: {fmt_pct(btc_signal['change24h'])} | "
            f"1h: {fmt_pct(btc_signal['change1h'])}"
        )
    else:
        last_two = list(btc_latest_two_colors[-2:])
        if len(last_two) < 2:
            last_two = [None] * (2 - len(last_two)) + last_two
        messages.append(
            "BTC B-Xtrender Color (last 2 closed 15m candles): "
            f"{fmt_color(last_two[0])} → {fmt_color(last_two[1])}"
        )

    buys = sort_buy_signals(alt_signals)
    sells = sort_sell_signals(alt_signals)

    # Keep the established group ordering; callers may pass only the
    # direction permitted by the display-only BTC color filter.
    if preferred_direction == "SELL":
        ordered = sells + buys
    else:
        ordered = buys + sells

    for item in ordered:
        dot = "🟢" if item["direction"] == "BUY" else "🔴"
        messages.append(
            f"{dot} {item['symbol']} | 24h: {fmt_pct(item['change24h'])} | "
            f"1h: {fmt_pct(item['change1h'])}"
        )
    return messages


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram secrets are not set; alert will only appear in the Actions log.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > 3900 and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    for chunk in chunks:
        response = SESSION.post(
            url,
            json={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True},
            timeout=25,
        )
        response.raise_for_status()
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {data}")


def run() -> int:
    state = load_state()
    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({
        str(item.get("symbol", "")).upper()
        for item in instruments if item.get("symbol")
    })
    btc_symbol = pick_btc_symbol(instruments)
    instrument_by_symbol = {
        str(item.get("symbol", "")).upper(): item for item in instruments
    }

    def market_tick_size(symbol: str) -> float:
        item = instrument_by_symbol.get(symbol.upper(), {})
        for key in ("tickSize", "tick_size", "ticksize", "priceIncrement"):
            try:
                value = float(item.get(key))
                if value > 0:
                    return value
            except (TypeError, ValueError):
                pass
        return 0.01

    diagnostics = {
        "total_markets": len(symbols),
        "signals": 0,
        "insufficient_history": 0,
        "no_color_alert": 0,
        "smc_not_confirmed": 0,
        "stale_candles": 0,
        "duplicates": 0,
        "fetch_or_analysis_error": 0,
    }
    seen = state[STATE_KEY]

    # BTC is always evaluated first. Its latest closed Color-line hue is used
    # later as a display-only direction filter; signal generation is unchanged.
    # BTC is exempt from SMC: its reportable signal requires only the
    # unchanged three-closed-candle B-Xtrender Color local pivot rule.
    btc_symbol, btc_data = analyze_market(btc_symbol, require_smc=False)
    btc_signal_for_priority: str | None = None
    btc_signal: dict | None = None
    btc_latest_two_colors = btc_data.get("latest_two_colors", [None, None])
    btc_latest_color = btc_data.get("latest_color")

    btc_reason = btc_data.get("reason", "fetch_or_analysis_error")
    if btc_reason == "signal":
        btc_signal_for_priority = btc_data["direction"]
        btc_candle_time = int(btc_data["candle_time"])
        now_ms = int(time.time() * 1000)
        if (now_ms - (btc_candle_time + INTERVAL_MS) > MAX_CANDLE_AGE_MS
                or btc_candle_time + INTERVAL_MS > now_ms):
            diagnostics["stale_candles"] += 1
        elif seen.get(btc_symbol) == btc_candle_time:
            diagnostics["duplicates"] += 1
        else:
            btc_signal = {
                "symbol": btc_symbol,
                **btc_data,
                "change24h": ticker_change(tickers.get(btc_symbol)),
            }
    else:
        diagnostics[btc_reason] = diagnostics.get(btc_reason, 0) + 1
        if btc_latest_color == "GREEN":
            btc_signal_for_priority = "BUY"
        elif btc_latest_color == "RED":
            btc_signal_for_priority = "SELL"

    LOG.info(
        "BTC_LEADER symbol=%s confirmed_signal=%s latest_color=%s reason=%s "
        "last_two_colors=%s",
        btc_symbol, btc_signal_for_priority, btc_latest_color, btc_reason,
        btc_latest_two_colors,
    )

    # Every other tradable contract is scanned independently. The BTC color
    # filter is deliberately not applied during signal generation.
    alt_symbols = [symbol for symbol in symbols if symbol != btc_symbol]
    found: list[dict] = []
    workers = max(2, min(12, int(os.getenv("SCAN_WORKERS", "8"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(analyze_market, symbol): symbol for symbol in alt_symbols}
        for future in as_completed(futures):
            symbol, data = future.result()
            reason = data.get("reason", "fetch_or_analysis_error")
            if reason != "signal":
                diagnostics[reason] = diagnostics.get(reason, 0) + 1
                continue

            candle_time = int(data["candle_time"])
            now_ms = int(time.time() * 1000)
            if (now_ms - (candle_time + INTERVAL_MS) > MAX_CANDLE_AGE_MS
                    or candle_time + INTERVAL_MS > now_ms):
                diagnostics["stale_candles"] += 1
                continue
            if seen.get(symbol) == candle_time:
                diagnostics["duplicates"] += 1
                continue

            found.append({
                "symbol": symbol,
                **data,
                "change24h": ticker_change(tickers.get(symbol)),
            })

    # Reporting rule: a fresh confirmed BTC signal is reported by itself.
    # Only when BTC has no reportable signal do we show its last-two-bar colors
    # and the altcoin signals matching BTC's latest CLOSED Color-line hue.
    if btc_signal is not None:
        display_direction = btc_signal["direction"]
        display_btc_signal = btc_signal
        display_signals = []
    else:
        if btc_latest_color == "GREEN":
            display_direction = "BUY"
        elif btc_latest_color == "RED":
            display_direction = "SELL"
        else:
            display_direction = None
        display_btc_signal = None
        display_signals = (
            [item for item in found if item["direction"] == display_direction]
            if display_direction is not None else []
        )

    # Preserve BTC-first reporting and existing 24h sorting within the one
    # visible direction. Hidden opposite-direction signals are not marked seen.
    report_ordered = ([display_btc_signal] if display_btc_signal is not None else []) + display_signals
    for item in report_ordered:
        seen[item["symbol"]] = int(item["candle_time"])

    messages = build_report_messages(
        display_btc_signal, btc_latest_two_colors,
        display_signals, display_direction
    )
    diagnostics["signals"] = len(report_ordered)
    diagnostics["display_direction"] = display_direction or "unavailable"
    diagnostics["hidden_opposite_signals"] = len(found) - len(display_signals)
    LOG.info(
        "SCAN_DIAGNOSTICS btc_display_priority=%s workers=%s %s",
        btc_signal_for_priority,
        workers,
        " ".join(f"{key}={value}" for key, value in diagnostics.items()),
    )
    if not report_ordered:
        if found and display_direction is not None:
            messages.append(
                f"No confirmed {display_direction} signals matching BTC's latest "
                f"B-Xtrender Color ({btc_latest_color}) in this scan."
            )
        elif display_direction is None and found:
            messages.append(
                "BTC latest B-Xtrender Color is unavailable; no signals displayed."
            )
        else:
            messages.append("No confirmed signals in this scan.")

    header = "Scanner 6 | Kraken Futures | 15m"
    send_telegram("\n".join([header] + messages))
    save_state(state)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        LOG.exception("Scanner 6 failed")
        sys.exit(1)
