#!/usr/bin/env python3
"""Scanner 7 — Kraken Futures | 15m LazyBear SQZMOM + LuxAlgo SMC.

The workflow is expected to invoke this file every five minutes. All signal
calculations use CLOSED 15-minute candles only. BTC confirmation controls only
final reporting; every tradable Futures contract is scanned independently.
"""
from __future__ import annotations

import email.utils
import json
import logging
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any

import requests

# Kraken Futures public endpoints
BASE_URL = "https://futures.kraken.com"
CHARTS_URL = f"{BASE_URL}/api/charts/v1"
INSTRUMENTS_URL = f"{BASE_URL}/derivatives/api/v3/instruments"
TICKERS_URL = f"{BASE_URL}/derivatives/api/v3/tickers"
TIMEFRAME = "15m"
INTERVAL_MS = 15 * 60 * 1000
EXPECTED_SCAN_INTERVAL_MS = 5 * 60 * 1000
MAX_DATA_DELAY_MS = INTERVAL_MS  # warn only when delay is GREATER than one candle
CANDLE_LIMIT = 500
WORKERS = max(2, min(24, int(os.getenv("SCAN_WORKERS", "12"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
STATE_KEY = "scanner7_sqzmom_luxalgo_smc_btc_gate_v3"
BTC_CONFIRM_CANDLES_AFTER_TRIGGER = 3
BTC_ALT_REPORT_WINDOW_MS = 60 * 60 * 1000
SMC_CONFIRM_LOOKBACK = 6

# LazyBear SQZMOM defaults (the histogram uses KC length 20)
BB_LENGTH = 20
BB_MULT = 2.0
KC_LENGTH = 20
KC_MULT = 1.5
USE_TRUE_RANGE = True

# LuxAlgo SMC defaults used by the supplied source
SMC_INTERNAL_PIVOT_LENGTH = 5
SMC_SWING_PIVOT_LENGTH = 50
SMC_OB_ATR_LENGTH = 200
SMC_FVG_AUTO_THRESHOLD = True

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner7")
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner7-Kraken-Futures/3.0", "Accept": "application/json"})
SERVER_DATE_MS: int | None = None
SERVER_DATE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Candle:
    time: int  # candle open timestamp, milliseconds
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def _timestamp_ms(value: Any) -> int:
    stamp = int(float(value))
    return stamp * 1000 if stamp < 100_000_000_000 else stamp


def request_json(url: str, params: dict | None = None, attempts: int = 4) -> Any:
    global SERVER_DATE_MS
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=25)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            date_header = response.headers.get("Date")
            if date_header:
                try:
                    dt = email.utils.parsedate_to_datetime(date_header)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    parsed_server_ms = int(dt.timestamp() * 1000)
                    with SERVER_DATE_LOCK:
                        SERVER_DATE_MS = max(SERVER_DATE_MS or parsed_server_ms, parsed_server_ms)
                except (TypeError, ValueError, OverflowError):
                    pass
            payload = response.json()
            if isinstance(payload, dict) and payload.get("result") == "error":
                raise RuntimeError(str(payload))
            return payload
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"Request failed: {url}: {last_error}")


def reference_now_ms() -> int:
    # Prefer Kraken's HTTP Date header; local UTC clock is the fallback.
    with SERVER_DATE_LOCK:
        server_ms = SERVER_DATE_MS
    return server_ms if server_ms is not None else int(time.time() * 1000)


def get_instruments() -> list[dict]:
    payload = request_json(INSTRUMENTS_URL)
    accepted = {"futures_inverse", "futures_vanilla", "flexible_futures"}
    rows = []
    for item in payload.get("instruments", []):
        symbol = str(item.get("symbol", "")).upper()
        kind = str(item.get("type", "")).lower()
        if not symbol or kind not in accepted:
            continue
        if item.get("tradeable") is False or item.get("suspended") is True:
            continue
        rows.append(item)
    if not rows:
        raise RuntimeError("Kraken returned no tradable Futures instruments")
    return rows


def get_tickers() -> dict[str, dict]:
    payload = request_json(TICKERS_URL)
    return {str(row.get("symbol", "")).upper(): row
            for row in payload.get("tickers", []) if row.get("symbol")}


def pick_btc_symbol(instruments: list[dict]) -> str:
    symbols = {str(x.get("symbol", "")).upper() for x in instruments}
    for candidate in ("PF_XBTUSD", "PI_XBTUSD", "FI_XBTUSD", "FF_XBTUSD", "PF_BTCUSD", "PI_BTCUSD"):
        if candidate in symbols:
            return candidate
    matches = sorted(s for s in symbols if "XBT" in s or "BTC" in s)
    if not matches:
        raise RuntimeError("Could not identify a BTC Futures contract")
    return matches[0]


def fetch_candles(symbol: str) -> list[Candle]:
    url = f"{CHARTS_URL}/trade/{symbol}/{TIMEFRAME}"
    payload = request_json(url, params={"count": CANDLE_LIMIT})
    now_ms = reference_now_ms()
    unique: dict[int, Candle] = {}
    for row in payload.get("candles", []):
        try:
            candle = Candle(
                time=_timestamp_ms(row["time"]), open=float(row["open"]),
                high=float(row["high"]), low=float(row["low"]),
                close=float(row["close"]), volume=float(row.get("volume", 0) or 0),
            )
            vals = (candle.open, candle.high, candle.low, candle.close, candle.volume)
            if not all(math.isfinite(v) for v in vals):
                continue
            if candle.high < max(candle.open, candle.close, candle.low):
                continue
            if candle.low > min(candle.open, candle.close, candle.high):
                continue
            if candle.time + INTERVAL_MS <= now_ms:
                unique[candle.time] = candle
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return [unique[k] for k in sorted(unique)]


def candle_delay_ms(candles: list[Candle], now_ms: int | None = None) -> int | None:
    if not candles:
        return None
    now_ms = reference_now_ms() if now_ms is None else now_ms
    return max(0, now_ms - (candles[-1].time + INTERVAL_MS))


def is_data_delayed(candles: list[Candle], now_ms: int | None = None) -> bool:
    age = candle_delay_ms(candles, now_ms)
    return age is None or age > MAX_DATA_DELAY_MS


# ---------------------------------------------------------------------------
# LazyBear SQZMOM — exact histogram value and four source color states
# ---------------------------------------------------------------------------
def sma(values: list[float | None], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if all(v is not None for v in window):
            out[i] = sum(float(v) for v in window) / length
    return out


def rolling_extreme(values: list[float], length: int, highest: bool) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    fn = max if highest else min
    for i in range(length - 1, len(values)):
        out[i] = fn(values[i - length + 1:i + 1])
    return out


def linreg_endpoint(values: list[float | None], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    x_mean = (length - 1) / 2.0
    denom = sum((x - x_mean) ** 2 for x in range(length))
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if any(v is None for v in window):
            continue
        y_mean = sum(float(v) for v in window) / length
        slope = sum((x - x_mean) * (float(window[x]) - y_mean)
                    for x in range(length)) / denom
        out[i] = y_mean + slope * (length - 1 - x_mean)
    return out


def sqzmom_histogram(candles: list[Candle]) -> list[float | None]:
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes: list[float | None] = [c.close for c in candles]
    highest = rolling_extreme(highs, KC_LENGTH, True)
    lowest = rolling_extreme(lows, KC_LENGTH, False)
    close_avg = sma(closes, KC_LENGTH)
    source: list[float | None] = [None] * len(candles)
    for i in range(len(candles)):
        if highest[i] is None or lowest[i] is None or close_avg[i] is None:
            continue
        midpoint = ((float(highest[i]) + float(lowest[i])) / 2.0 + float(close_avg[i])) / 2.0
        source[i] = candles[i].close - midpoint
    return linreg_endpoint(source, KC_LENGTH)


def histogram_colors(histogram: list[float | None]) -> list[str | None]:
    colors: list[str | None] = [None] * len(histogram)
    for i, value in enumerate(histogram):
        if value is None:
            continue
        prev = histogram[i - 1] if i else None
        previous = 0.0 if prev is None else float(prev)
        if value > 0:
            colors[i] = "LIGHT_GREEN" if value > previous else "DARK_GREEN"
        else:
            colors[i] = "LIGHT_RED" if value < previous else "DARK_RED"
    return colors


BUY_PATTERNS = {
    ("LIGHT_RED", "DARK_RED", "DARK_RED"),
    ("DARK_GREEN", "LIGHT_GREEN", "LIGHT_GREEN"),
}
SELL_PATTERNS = {
    ("LIGHT_GREEN", "DARK_GREEN", "DARK_GREEN"),
    ("DARK_RED", "LIGHT_RED", "LIGHT_RED"),
}


def detect_sqzmom_signal(candles: list[Candle]) -> tuple[str | None, list[str] | None, str | None]:
    colors = histogram_colors(sqzmom_histogram(candles))
    latest = colors[-1] if colors else None
    last_three = colors[-3:]
    if len(last_three) != 3 or any(x is None for x in last_three):
        return None, None, latest
    pattern = tuple(str(x) for x in last_three)
    if pattern in BUY_PATTERNS:
        return "BUY", list(pattern), latest
    if pattern in SELL_PATTERNS:
        return "SELL", list(pattern), latest
    return None, list(pattern), latest


# ---------------------------------------------------------------------------
# LuxAlgo SMC reconstruction: internal/swing OBs + all active FVGs
# ---------------------------------------------------------------------------
def _true_ranges(candles: list[Candle]) -> list[float]:
    out: list[float] = []
    previous: float | None = None
    for c in candles:
        tr = c.high - c.low if previous is None else max(
            c.high - c.low, abs(c.high - previous), abs(c.low - previous))
        out.append(tr)
        previous = c.close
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


def smc_active_zones(candles: list[Candle]) -> dict[str, list[tuple[float, float, str]]]:
    """Return every currently active LuxAlgo-style directional OB/FVG interval.

    Each tuple is (lower price, upper price, family). Boxes are invalidated
    individually using the supplied LuxAlgo source's High/Low mitigation.
    The scan intentionally does not truncate active zones to the visible-box
    count: every still-valid box participates in confirmation.
    """
    empty: dict[str, list[tuple[float, float, str]]] = {"BUY": [], "SELL": []}
    n = len(candles)
    if n < SMC_OB_ATR_LENGTH + 5:
        return empty
    highs, lows, closes = ([getattr(c, field) for c in candles]
                           for field in ("high", "low", "close"))
    trs = _true_ranges(candles)
    atr = _rma(trs, SMC_OB_ATR_LENGTH)
    parsed_highs: list[float] = []
    parsed_lows: list[float] = []
    for i, c in enumerate(candles):
        high_vol = atr[i] is not None and (c.high - c.low) >= 2.0 * float(atr[i])
        parsed_highs.append(c.low if high_vol else c.high)
        parsed_lows.append(c.high if high_vol else c.low)

    trackers = {
        (kind, side): {"level": None, "crossed": False, "index": None}
        for kind in ("internal", "swing") for side in ("high", "low")
    }
    legs = {"internal": 0, "swing": 0}
    obs: dict[str, list[tuple[float, float]]] = {
        "internal_bullish": [], "internal_bearish": [],
        "swing_bullish": [], "swing_bearish": [],
    }
    fvgs: list[tuple[float, float, str]] = []
    abs_delta_cum = 0.0

    def update_structure(i: int, size: int, kind: str) -> None:
        if i < size:
            return
        pivot = i - size
        start = i - size + 1
        new_leg = legs[kind]
        if highs[pivot] > max(highs[start:i + 1]):
            new_leg = 0
        elif lows[pivot] < min(lows[start:i + 1]):
            new_leg = 1
        if new_leg == legs[kind]:
            return
        old_leg = legs[kind]
        legs[kind] = new_leg
        if old_leg == 1 and new_leg == 0:
            trackers[(kind, "high")].update(level=highs[pivot], crossed=False, index=pivot)
        elif old_leg == 0 and new_leg == 1:
            trackers[(kind, "low")].update(level=lows[pivot], crossed=False, index=pivot)

    for i, c in enumerate(candles):
        update_structure(i, SMC_SWING_PIVOT_LENGTH, "swing")
        update_structure(i, SMC_INTERNAL_PIVOT_LENGTH, "internal")
        for kind in ("internal", "swing"):
            high_t = trackers[(kind, "high")]
            level = high_t["level"]
            prev_close = closes[i - 1] if i else None
            if level is not None and not high_t["crossed"] and prev_close is not None and prev_close <= level < c.close:
                high_t["crossed"] = True
                pivot_idx = int(high_t["index"])
                if kind != "internal" or trackers[("internal", "high")]["level"] != trackers[("swing", "high")]["level"]:
                    segment = parsed_lows[pivot_idx:i]
                    if segment:
                        k = pivot_idx + segment.index(min(segment))
                        obs[f"{kind}_bullish"].insert(0, (parsed_lows[k], parsed_highs[k]))
            low_t = trackers[(kind, "low")]
            level = low_t["level"]
            if level is not None and not low_t["crossed"] and prev_close is not None and prev_close >= level > c.close:
                low_t["crossed"] = True
                pivot_idx = int(low_t["index"])
                if kind != "internal" or trackers[("internal", "low")]["level"] != trackers[("swing", "low")]["level"]:
                    segment = parsed_highs[pivot_idx:i]
                    if segment:
                        k = pivot_idx + segment.index(max(segment))
                        obs[f"{kind}_bearish"].insert(0, (parsed_lows[k], parsed_highs[k]))

        # Original SMC High/Low OB invalidation; remove only the invalid box.
        for key in ("internal_bullish", "swing_bullish"):
            obs[key] = [z for z in obs[key] if not (c.low < z[0])]
        for key in ("internal_bearish", "swing_bearish"):
            obs[key] = [z for z in obs[key] if not (c.high > z[1])]

        # FVGs are independently retained until their own far boundary is crossed.
        kept = []
        for top, bottom, bias in fvgs:
            invalid = (c.low < bottom) if bias == "BUY" else (c.high > top)
            if not invalid:
                kept.append((top, bottom, bias))
        fvgs = kept

        # LuxAlgo request.security tuple on the chart timeframe: prior close/open,
        # current high/low, and high/low from two bars back.
        if i >= 1:
            last_close, last_open = candles[i - 1].close, candles[i - 1].open
            delta = (last_close - last_open) / (last_open * 100.0) if last_open else 0.0
            abs_delta_cum += abs(delta)
            threshold = (abs_delta_cum / i) * 2.0 if SMC_FVG_AUTO_THRESHOLD else 0.0
            if i >= 2:
                two_back = candles[i - 2]
                if c.low > two_back.high and last_close > two_back.high and delta > threshold:
                    fvgs.insert(0, (c.low, two_back.high, "BUY"))
                if c.high < two_back.low and last_close < two_back.low and -delta > threshold:
                    fvgs.insert(0, (c.high, two_back.low, "SELL"))

    result = {"BUY": [], "SELL": []}
    for key, direction in (("internal_bullish", "BUY"), ("swing_bullish", "BUY"),
                           ("internal_bearish", "SELL"), ("swing_bearish", "SELL")):
        result[direction].extend((min(a, b), max(a, b), "OB") for a, b in obs[key])
    for top, bottom, direction in fvgs:
        result[direction].append((min(top, bottom), max(top, bottom), "FVG"))
    return result


def candle_touches_zones(candle: Candle, zones: list[tuple[float, float, str]]) -> bool:
    # Full candle range (wick + body); exact boundary contact is included.
    return any(candle.high >= bottom and candle.low <= top for bottom, top, _ in zones)


def smc_confirmation(candles: list[Candle], direction: str) -> tuple[bool, int, int]:
    if len(candles) < SMC_CONFIRM_LOOKBACK:
        return False, 0, 0
    zones = smc_active_zones(candles)
    matching = zones[direction]
    hit = any(candle_touches_zones(c, matching) for c in candles[-SMC_CONFIRM_LOOKBACK:])
    return hit, len(zones["BUY"]), len(zones["SELL"])


# ---------------------------------------------------------------------------
# Market metrics, analysis and report formatting (English only)
# ---------------------------------------------------------------------------
def ticker_change_24h(ticker: dict | None) -> float | None:
    if not ticker:
        return None
    try:
        value = ticker.get("change24h")
        if value is not None:
            return float(value)
        last, opening = ticker.get("last"), ticker.get("open24h")
        if last is not None and opening not in (None, 0, "0"):
            return (float(last) / float(opening) - 1.0) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def change_1h(candles: list[Candle]) -> float | None:
    if len(candles) < 5:
        return None
    five = candles[-5:]
    if any(five[i].time - five[i - 1].time != INTERVAL_MS for i in range(1, 5)):
        return None
    if five[0].close == 0:
        return None
    return (five[-1].close / five[0].close - 1.0) * 100.0


def fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def analyze_candles(candles: list[Candle], now_ms: int | None = None) -> dict[str, Any]:
    if len(candles) < 250:
        return {"reason": "insufficient_history", "candle_count": len(candles)}
    delay = candle_delay_ms(candles, now_ms)
    if delay is None:
        return {"reason": "no_candles"}
    sqz_direction, pattern, latest_color = detect_sqzmom_signal(candles)
    buy_zones = sell_zones = 0
    if len(candles) >= SMC_OB_ATR_LENGTH + 5:
        zones = smc_active_zones(candles)
        buy_zones, sell_zones = len(zones["BUY"]), len(zones["SELL"])
        side_zones = zones[sqz_direction] if sqz_direction else []
        smc_hit = any(candle_touches_zones(c, side_zones) for c in candles[-SMC_CONFIRM_LOOKBACK:])
    else:
        smc_hit = False
    return {
        "reason": "ok",
        "sqzmom_direction": sqz_direction,
        "sqzmom_pattern": pattern,
        "last_sqzmom_color": latest_color or "N/A",
        "smc_confirmed": bool(sqz_direction and smc_hit),
        "direction": sqz_direction if sqz_direction and smc_hit else None,
        "active_buy_boxes": buy_zones,
        "active_sell_boxes": sell_zones,
        "candle_time": candles[-1].time,
        "candle_delay_ms": delay,
        "change1h": change_1h(candles),
    }


def analyze_market(symbol: str) -> tuple[str, dict[str, Any]]:
    try:
        candles = fetch_candles(symbol)
        return symbol, {"candles": candles, **analyze_candles(candles)}
    except Exception as exc:
        LOG.warning("Market %s fetch/analysis failed: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc), "candles": []}


def sort_signals(items: list[dict[str, Any]], direction: str) -> list[dict[str, Any]]:
    def rank(item: dict[str, Any]) -> tuple[bool, float]:
        value = item.get("change24h")
        if value is None:
            return True, 0.0
        # BUY: strongest positive first. SELL: largest negative magnitude first.
        return False, -float(value) if direction == "BUY" else float(value)
    return sorted((x for x in items if x["direction"] == direction), key=rank)


def signal_line(item: dict[str, Any]) -> str:
    dot = "🟢" if item["direction"] == "BUY" else "🔴"
    return (f"{dot} {item['symbol']} | {item['direction']} | "
            f"24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")


def data_warning_lines(delayed: list[tuple[str, int]], failed: list[str]) -> list[str]:
    lines: list[str] = []
    if delayed:
        lines.append("⚠️ DATA DELAY WARNING — latest closed 15m candle is more than one candle late:")
        for symbol, age in sorted(delayed, key=lambda x: x[1], reverse=True):
            lines.append(f"- {symbol}: {age / 60000:.1f} minutes since last candle close")
    if failed:
        lines.append("⚠️ DATA UNAVAILABLE — live market data could not be validated:")
        lines.extend(f"- {symbol}: fetch/analysis failed" for symbol in sorted(failed))
    return lines


def build_report(btc_item: dict[str, Any], alt_items: list[dict[str, Any]],
                 delayed: list[tuple[str, int]], failed: list[str]) -> str:
    direction = btc_item["direction"]
    title = "Scanner 7 | Kraken Futures | 15m | SQZMOM + LuxAlgo SMC"
    lines = [title, f"BTC CONFIRMED: {signal_line(btc_item)}",
             f"BTC SMC: wick/body touch confirmed within last {SMC_CONFIRM_LOOKBACK} closed candles",
             ""]
    ordered = sort_signals(alt_items, direction)
    if ordered:
        lines.append(f"NEW SAME-DIRECTION ALTCOIN SIGNALS ({direction}):")
        lines.extend(signal_line(item) for item in ordered)
    else:
        lines.append(f"No new confirmed {direction} altcoin signals in this scan.")
    warnings = data_warning_lines(delayed, failed)
    if warnings:
        lines.extend(["", *warnings])
    else:
        lines.extend(["", "DATA STATUS: OK — all scanned latest closed 15m candles are within the 15-minute delay limit."])
    return "\n".join(lines)


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram credentials are missing; report will be written to the Actions log only")
        LOG.info("REPORT\n%s", message)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks: list[str] = []
    current = ""
    for line in message.splitlines():
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > 3900 and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    for chunk in chunks:
        response = SESSION.post(url, json={"chat_id": chat_id, "text": chunk,
                                          "disable_web_page_preview": True}, timeout=25)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {result}")


# ---------------------------------------------------------------------------
# Persistent BTC pending-confirmation and one-hour altcoin reporting state
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"schema_version": 73, STATE_KEY: {
            "last_btc_trigger_candle": None, "pending_btc": None,
            "active_btc_cycle": None, "last_seen_alt_candles": {},
            "last_reported_alt_candles": {}, "buffered_alt_signals": [],
        }}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read state file {STATE_PATH}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    data = state.setdefault(STATE_KEY, {})
    data.setdefault("last_btc_trigger_candle", None)
    data.setdefault("pending_btc", None)
    data.setdefault("active_btc_cycle", None)
    data.setdefault("last_seen_alt_candles", {})
    data.setdefault("last_reported_alt_candles", {})
    data.setdefault("buffered_alt_signals", [])
    state["schema_version"] = 73
    return state


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def run() -> int:
    state = load_state()
    ss = state[STATE_KEY]
    now_ms = reference_now_ms()
    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({str(row.get("symbol", "")).upper() for row in instruments if row.get("symbol")})
    btc_symbol = pick_btc_symbol(instruments)

    # Fetch BTC first, then scan every other tradable contract independently.
    btc_name, btc_data = analyze_market(btc_symbol)
    if btc_name != btc_symbol:
        raise RuntimeError("BTC analysis returned an unexpected symbol")
    btc_confirmed_item: dict[str, Any] | None = None
    pending = ss.get("pending_btc")
    btc_delay_ok = btc_data.get("reason") == "ok" and int(btc_data.get("candle_delay_ms") or 0) <= MAX_DATA_DELAY_MS
    btc_candles: list[Candle] = btc_data.get("candles", [])
    latest_btc_time = int(btc_data["candle_time"]) if btc_data.get("reason") == "ok" else None

    # Start a pending BTC confirmation window only once per SQZMOM trigger candle.
    if btc_delay_ok and btc_data.get("sqzmom_direction") in ("BUY", "SELL") and latest_btc_time is not None:
        if ss.get("last_btc_trigger_candle") != latest_btc_time:
            pending = {
                "direction": btc_data["sqzmom_direction"],
                "signal_candle_time": latest_btc_time,
                "pattern": btc_data.get("sqzmom_pattern"),
            }
            ss["last_btc_trigger_candle"] = latest_btc_time
            ss["pending_btc"] = pending
            LOG.info("BTC_SQZMOM_TRIGGER direction=%s candle=%s; waiting up to %s subsequent closed candles",
                     pending["direction"], latest_btc_time, BTC_CONFIRM_CANDLES_AFTER_TRIGGER)

    pending = ss.get("pending_btc")
    if pending and btc_delay_ok and latest_btc_time is not None:
        signal_time = int(pending["signal_candle_time"])
        elapsed = max(0, (latest_btc_time - signal_time) // INTERVAL_MS)
        if latest_btc_time < signal_time or (latest_btc_time - signal_time) % INTERVAL_MS != 0:
            LOG.warning("BTC pending confirmation candle sequence is discontinuous; resetting pending trigger")
            ss["pending_btc"] = None
            pending = None
        elif elapsed > BTC_CONFIRM_CANDLES_AFTER_TRIGGER:
            LOG.info("BTC pending trigger expired without SMC confirmation")
            ss["pending_btc"] = None
            pending = None
        else:
            direction = str(pending["direction"])
            confirmed, buy_count, sell_count = smc_confirmation(btc_candles, direction)
            LOG.info("BTC_SMC_CHECK direction=%s elapsed_closed_bars=%s/%s confirmed=%s active_buy_boxes=%s active_sell_boxes=%s",
                     direction, elapsed, BTC_CONFIRM_CANDLES_AFTER_TRIGGER, confirmed, buy_count, sell_count)
            if confirmed:
                btc_confirmed_item = {
                    "symbol": btc_symbol, "direction": direction,
                    "change24h": ticker_change_24h(tickers.get(btc_symbol)),
                    "change1h": btc_data.get("change1h"),
                    "candle_time": latest_btc_time,
                    "signal_candle_time": signal_time,
                }
                ss["active_btc_cycle"] = {
                    "direction": direction, "confirmed_at_ms": now_ms,
                    "expires_at_ms": now_ms + BTC_ALT_REPORT_WINDOW_MS,
                    "btc_signal_candle_time": signal_time,
                }
                ss["pending_btc"] = None
                LOG.info("BTC_SIGNAL_CONFIRMED direction=%s; one-hour same-direction altcoin window opened", direction)


    alt_symbols = [s for s in symbols if s != btc_symbol]
    results: dict[str, dict[str, Any]] = {btc_symbol: btc_data}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(analyze_market, symbol): symbol for symbol in alt_symbols}
        for future in as_completed(futures):
            symbol, data = future.result()
            results[symbol] = data

    # Collect freshness diagnostics for the complete scan. Delayed markets are
    # excluded from new signals; they remain visible in the final report warning.
    delayed: list[tuple[str, int]] = []
    failed: list[str] = []
    for symbol, data in results.items():
        if data.get("reason") != "ok":
            failed.append(symbol)
            continue
        age = int(data.get("candle_delay_ms") or 0)
        if age > MAX_DATA_DELAY_MS:
            delayed.append((symbol, age))
            data["direction"] = None
            data["smc_confirmed"] = False

    # Keep fresh, confirmed altcoin signals in a buffer even while BTC is
    # waiting for SMC. The final display filter is applied only after scanning.
    last_seen = ss["last_seen_alt_candles"]
    buffered = ss["buffered_alt_signals"]
    fresh_alt_events: list[dict[str, Any]] = []
    for symbol in alt_symbols:
        data = results.get(symbol, {})
        if data.get("reason") != "ok" or data.get("direction") not in ("BUY", "SELL"):
            continue
        candle_time = int(data["candle_time"])
        if last_seen.get(symbol) == candle_time:
            continue
        last_seen[symbol] = candle_time
        item = {
            "symbol": symbol, "direction": data["direction"],
            "change24h": ticker_change_24h(tickers.get(symbol)),
            "change1h": data.get("change1h"), "candle_time": candle_time,
        }
        fresh_alt_events.append(item)
        buffered.append(item)

    # Buffer is only useful around a pending BTC trigger; cap retention to 3h.
    newest_time = max((int(x.get("candle_time", 0)) for x in buffered), default=now_ms)
    buffered[:] = [x for x in buffered if newest_time - int(x.get("candle_time", 0)) <= 3 * 60 * 60 * 1000]


    # Report trigger 1: BTC just confirmed. Include same-direction fresh/buffered
    # signals from the period since the initial BTC SQZMOM trigger.
    reports: list[dict[str, Any]] = []
    if btc_confirmed_item:
        trigger_time = int(btc_confirmed_item["signal_candle_time"])
        direction = btc_confirmed_item["direction"]
        candidates = [x for x in buffered if x["direction"] == direction
                      and int(x["candle_time"]) >= trigger_time]
        reports.extend(candidates)
        ss["buffered_alt_signals"] = [x for x in buffered if int(x["candle_time"]) > trigger_time]

    # Report trigger 2: during the BTC one-hour window, only newly discovered
    # same-direction altcoin signals are reportable; BTC need not signal again.
    cycle = ss.get("active_btc_cycle")
    if cycle and now_ms > int(cycle["expires_at_ms"]):
        LOG.info("BTC one-hour reporting window expired; BTC gate is active again")
        ss["active_btc_cycle"] = None
        cycle = None
    if cycle:
        direction = str(cycle["direction"])
        reports.extend(x for x in fresh_alt_events if x["direction"] == direction)

    # Deduplicate by symbol + closed-candle timestamp; BTC is only included in
    # the initial confirmation report, never repeated in subsequent alt reports.
    last_reported = ss["last_reported_alt_candles"]
    unique_reports: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()
    for item in reports:
        key = (item["symbol"], int(item["candle_time"]))
        if key in seen_keys or last_reported.get(item["symbol"]) == int(item["candle_time"]):
            continue
        seen_keys.add(key)
        unique_reports.append(item)
        last_reported[item["symbol"]] = int(item["candle_time"])

    if btc_confirmed_item:
        message = build_report(btc_confirmed_item, unique_reports, delayed, failed)
        send_telegram(message)
        LOG.info("FINAL_REPORT_SENT event=BTC_CONFIRMED direction=%s new_altcoins=%s", btc_confirmed_item["direction"], len(unique_reports))
    elif cycle and unique_reports:
        # During the one-hour window, report only new same-direction altcoins.
        direction = str(cycle["direction"])
        lines = [f"Scanner 7 | Kraken Futures | 15m | BTC {direction} REPORTING WINDOW",
                 f"BTC confirmed direction: {direction}",
                 "NEW SAME-DIRECTION ALTCOIN SIGNALS:"]
        lines.extend(signal_line(x) for x in sort_signals(unique_reports, direction))
        warnings = data_warning_lines(delayed, failed)
        lines.extend(["", *(warnings if warnings else ["DATA STATUS: OK — latest closed 15m candles are within the 15-minute delay limit."])])
        send_telegram("\n".join(lines))
        LOG.info("FINAL_REPORT_SENT event=NEW_ALTCOIN_SIGNALS direction=%s count=%s", direction, len(unique_reports))
    else:
        LOG.info("No final Telegram report: BTC pending=%s active_cycle=%s fresh_alt_events=%s",
                 bool(ss.get("pending_btc")), bool(cycle), len(fresh_alt_events))
        if delayed or failed:
            LOG.warning("DATA QUALITY: %s delayed markets, %s failed markets; warnings will be attached to the next final report",
                         len(delayed), len(failed))

    save_state(state)
    return 0


# ---------------------------------------------------------------------------
# Deterministic self-tests
# ---------------------------------------------------------------------------
def _self_test() -> None:
    # SQZMOM color mappings.
    assert ("LIGHT_RED", "DARK_RED", "DARK_RED") in BUY_PATTERNS
    assert ("DARK_GREEN", "LIGHT_GREEN", "LIGHT_GREEN") in BUY_PATTERNS
    assert ("LIGHT_GREEN", "DARK_GREEN", "DARK_GREEN") in SELL_PATTERNS
    assert ("DARK_RED", "LIGHT_RED", "LIGHT_RED") in SELL_PATTERNS

    # Full candle range: body OR wick overlap, including exact boundary touch.
    zone = (100.0, 105.0, "OB")
    wick_touch = Candle(0, 108.0, 109.0, 104.0, 107.0)
    body_touch = Candle(0, 99.0, 102.0, 98.0, 101.0)
    no_touch = Candle(0, 106.0, 108.0, 105.1, 107.0)
    assert candle_touches_zones(wick_touch, [zone])
    assert candle_touches_zones(body_touch, [zone])
    assert not candle_touches_zones(no_touch, [zone])

    # Data freshness boundary: exactly one candle late is allowed; more is warned.
    now = 10 * INTERVAL_MS
    fresh = [Candle(now - 2 * INTERVAL_MS, 1, 1, 1, 1)]
    delayed = [Candle(now - 3 * INTERVAL_MS, 1, 1, 1, 1)]
    assert not is_data_delayed(fresh, now)
    assert is_data_delayed(delayed, now)

    # Ranking: BUY strongest gain first; SELL largest negative first.
    rows = [
        {"symbol": "B1", "direction": "BUY", "change24h": 2.0},
        {"symbol": "B2", "direction": "BUY", "change24h": 9.0},
        {"symbol": "S1", "direction": "SELL", "change24h": -2.0},
        {"symbol": "S2", "direction": "SELL", "change24h": -8.0},
    ]
    assert [x["symbol"] for x in sort_signals(rows, "BUY")] == ["B2", "B1"]
    assert [x["symbol"] for x in sort_signals(rows, "SELL")] == ["S2", "S1"]
    print("Scanner 7 self-tests: OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        try:
            sys.exit(run())
        except Exception:
            LOG.exception("Scanner 7 execution failed")
            sys.exit(1)
