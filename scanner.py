#!/usr/bin/env python3
"""Scanner 7.94 - Impulse MACD confirmation update.

All original signal filters remain unchanged except replacing standard MACD
confirmation/report calculations with LazyBear Impulse MACD. BTC Technical
Ratings remain informational only. Each symbol's signal still requires its own
30m Impulse MACD position-based direction, and every reported signal must agree
with BTC 30m Impulse MACD. Other BTC timeframes remain report-only.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
import tempfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
# Kraken Futures endpoints and scanner settings
# ---------------------------------------------------------------------------
BASE_URL = "https://futures.kraken.com"
CHARTS_URL = f"{BASE_URL}/api/charts/v1"
INSTRUMENTS_URL = f"{BASE_URL}/derivatives/api/v3/instruments"
TICKERS_URL = f"{BASE_URL}/derivatives/api/v3/tickers"
SQZ_TIMEFRAME = "15m"
TF_15M = "15m"
SQZ_INTERVAL_MS = 15 * 60 * 1000
INTERVAL_15M_MS = 15 * 60 * 1000
MACD_TIMEFRAME = "30m"
MACD_INTERVAL_MS = 30 * 60 * 1000
BTC_MACD_REPORT_INTERVALS = {
    "1d": 24 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "5m": 5 * 60 * 1000,
}
IMPULSE_LENGTH = 34
IMPULSE_SIGNAL_LENGTH = 9
CANDLE_LIMIT = 500
WORKERS = max(2, min(20, int(os.getenv("SCAN_WORKERS", "10"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
# New key isolates this version from earlier FVG-based Scanner 7 state.
STATE_KEY = "scanner794_sqzmom15m_adx5m_macd5m15m1h_btcgates_v1"
TV_SCAN_URL = "https://scanner.tradingview.com/global/scan"
TV_INTERVAL_COLUMNS = {"5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": ""}

# LazyBear SQZMOM source inputs. Histogram val uses KC length 20; the other
# inputs are retained here to document the exact source defaults.
BB_LENGTH = 20
BB_MULT = 2.0
KC_LENGTH = 20
KC_MULT = 1.5
USE_TRUE_RANGE = True


# ADX confirmation: standard Wilder DMI/ADX must exceed 20 on both 5m and 15m.
ADX_LENGTH = 14
ADX_MINIMUM = 20.0  # Signals require ADX strictly greater than 20.
SIGNAL_COOLDOWN_MS = 60 * 60 * 1000  # Per-symbol, shared BUY/SELL cooldown.

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner7.94")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner7.94-BTC-Impulse-MACD-Gates/1.0", "Accept": "application/json"})


@dataclass(frozen=True)
class Candle:
    time: int  # open timestamp in milliseconds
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
            if not isinstance(payload, dict):
                raise RuntimeError("Kraken returned a non-object JSON payload")
            if payload.get("result") == "error":
                raise RuntimeError(str(payload))
            return payload
        except Exception as exc:  # retry transient API/network failures
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.0 + attempt * 1.5)
    raise RuntimeError(f"Request failed: {url}: {last_error}")


def get_instruments() -> list[dict]:
    payload = request_json(INSTRUMENTS_URL)
    instruments = payload.get("instruments", [])
    accepted_types = {"futures_inverse", "futures_vanilla", "flexible_futures"}
    result: list[dict] = []
    for item in instruments:
        symbol = str(item.get("symbol", "")).upper()
        kind = str(item.get("type", "")).lower()
        if not symbol or kind not in accepted_types:
            continue
        if item.get("tradeable") is False or item.get("suspended") is True:
            continue
        result.append(item)
    if not result:
        raise RuntimeError("Kraken returned no tradable Futures instruments")
    return result


def get_tickers() -> dict[str, dict]:
    payload = request_json(TICKERS_URL)
    return {
        str(row.get("symbol", "")).upper(): row
        for row in payload.get("tickers", [])
        if row.get("symbol")
    }


def pick_btc_symbol(instruments: list[dict]) -> str:
    symbols = {str(row.get("symbol", "")).upper() for row in instruments}
    for candidate in ("PF_XBTUSD", "PI_XBTUSD", "FI_XBTUSD", "FF_XBTUSD", "PF_BTCUSD", "PI_BTCUSD"):
        if candidate in symbols:
            return candidate
    candidates = sorted(s for s in symbols if "XBT" in s or "BTC" in s)
    if not candidates:
        raise RuntimeError("Could not identify a BTC futures contract on Kraken")
    return candidates[0]


def _timestamp_ms(value: Any) -> int:
    stamp = int(float(value))
    # Kraken chart timestamps are normally milliseconds; tolerate seconds.
    return stamp * 1000 if stamp < 100_000_000_000 else stamp


def fetch_candles(symbol: str, timeframe: str, interval_ms: int) -> list[Candle]:
    url = f"{CHARTS_URL}/trade/{symbol}/{timeframe}"
    payload = request_json(url, params={"count": CANDLE_LIMIT})
    now_ms = int(time.time() * 1000)
    unique: dict[int, Candle] = {}
    for row in payload.get("candles", []):
        try:
            candle = Candle(
                time=_timestamp_ms(row["time"]),
                open=float(row["open"]), high=float(row["high"]),
                low=float(row["low"]), close=float(row["close"]),
                volume=float(row.get("volume", 0) or 0),
            )
            if not all(math.isfinite(v) for v in (candle.open, candle.high, candle.low, candle.close)):
                continue
            if candle.high < max(candle.open, candle.close, candle.low):
                continue
            if candle.low > min(candle.open, candle.close, candle.high):
                continue
            if candle.time + interval_ms <= now_ms:
                unique[candle.time] = candle
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return [unique[key] for key in sorted(unique)]


def candle_is_stale(candle: Candle, interval_ms: int, now_ms: int | None = None) -> bool:
    """Allow at most one full bar of lag; reject future or older candles."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    expected_latest_open = (now_ms // interval_ms) * interval_ms - interval_ms
    lag_ms = expected_latest_open - candle.time
    return lag_ms < 0 or lag_ms > interval_ms


# ---------------------------------------------------------------------------
# SQZMOM_LB: exact LazyBear histogram `val` and bcolor semantics
# ---------------------------------------------------------------------------
def sma(values: list[float | None], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if all(value is not None for value in window):
            out[i] = sum(float(value) for value in window) / length
    return out


def rolling_extreme(values: list[float], length: int, highest: bool) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    fn = max if highest else min
    for i in range(length - 1, len(values)):
        out[i] = fn(values[i - length + 1:i + 1])
    return out


def linreg_endpoint(values: list[float | None], length: int) -> list[float | None]:
    """Equivalent to Pine linreg(source, length, 0)."""
    out: list[float | None] = [None] * len(values)
    x_mean = (length - 1) / 2.0
    denominator = sum((x - x_mean) ** 2 for x in range(length))
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if any(value is None for value in window):
            continue
        y_mean = sum(float(value) for value in window) / length
        slope = sum((x - x_mean) * (float(window[x]) - y_mean) for x in range(length)) / denominator
        out[i] = y_mean + slope * (length - 1 - x_mean)
    return out


def sqzmom_histogram(candles: list[Candle]) -> list[float | None]:
    """LazyBear: linreg(close - avg(avg(highest, lowest), sma(close)), 20, 0)."""
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes: list[float | None] = [c.close for c in candles]
    highest = rolling_extreme(highs, KC_LENGTH, True)
    lowest = rolling_extreme(lows, KC_LENGTH, False)
    close_average = sma(closes, KC_LENGTH)
    source: list[float | None] = [None] * len(candles)
    for i in range(len(candles)):
        if highest[i] is None or lowest[i] is None or close_average[i] is None:
            continue
        mid_hl = (float(highest[i]) + float(lowest[i])) / 2.0
        source[i] = closes[i] - ((mid_hl + float(close_average[i])) / 2.0)
    return linreg_endpoint(source, KC_LENGTH)


def histogram_color(value: float, previous: float) -> str:
    # Pine: val>0 ? (val>nz(val[1]) ? lime : green)
    #                 : (val<nz(val[1]) ? red : maroon)
    if value > 0.0:
        return "LIGHT_GREEN" if value > previous else "DARK_GREEN"
    return "LIGHT_RED" if value < previous else "DARK_RED"


def histogram_colors(histogram: list[float | None]) -> list[str | None]:
    colors: list[str | None] = [None] * len(histogram)
    for i, value in enumerate(histogram):
        if value is None:
            continue
        previous = histogram[i - 1] if i > 0 else None
        colors[i] = histogram_color(float(value), 0.0 if previous is None else float(previous))
    return colors


def sqzmom_direction_from_colors(last_three: list[str | None]) -> str | None:
    """Scanner 7.3 rule: latest closed color + either of prior two colors."""
    if len(last_three) != 3 or any(color is None for color in last_three):
        return None
    previous_two = last_three[:2]
    latest = last_three[2]
    if latest == "DARK_GREEN" and "LIGHT_GREEN" in previous_two:
        return "SELL"
    if latest == "LIGHT_RED" and "DARK_RED" in previous_two:
        return "SELL"
    if latest == "DARK_RED" and "LIGHT_RED" in previous_two:
        return "BUY"
    if latest == "LIGHT_GREEN" and "DARK_GREEN" in previous_two:
        return "BUY"
    return None


def adx_values(candles: list[Candle], length: int = ADX_LENGTH) -> list[float | None]:
    """Calculate standard Wilder ADX from the supplied candle timeframe."""
    n = len(candles)
    result: list[float | None] = [None] * n
    if n < (2 * length):
        return result

    plus_dm: list[float] = [0.0] * n
    minus_dm: list[float] = [0.0] * n
    true_range: list[float] = [0.0] * n
    for i in range(1, n):
        up_move = candles[i].high - candles[i - 1].high
        down_move = candles[i - 1].low - candles[i].low
        plus_dm[i] = up_move if up_move > down_move and up_move > 0 else 0.0
        minus_dm[i] = down_move if down_move > up_move and down_move > 0 else 0.0
        true_range[i] = max(
            candles[i].high - candles[i].low,
            abs(candles[i].high - candles[i - 1].close),
            abs(candles[i].low - candles[i - 1].close),
        )

    smoothed_tr: list[float | None] = [None] * n
    smoothed_plus: list[float | None] = [None] * n
    smoothed_minus: list[float | None] = [None] * n
    first = length
    smoothed_tr[first] = sum(true_range[1:first + 1])
    smoothed_plus[first] = sum(plus_dm[1:first + 1])
    smoothed_minus[first] = sum(minus_dm[1:first + 1])
    for i in range(first + 1, n):
        smoothed_tr[i] = float(smoothed_tr[i - 1]) - float(smoothed_tr[i - 1]) / length + true_range[i]
        smoothed_plus[i] = float(smoothed_plus[i - 1]) - float(smoothed_plus[i - 1]) / length + plus_dm[i]
        smoothed_minus[i] = float(smoothed_minus[i - 1]) - float(smoothed_minus[i - 1]) / length + minus_dm[i]

    dx: list[float | None] = [None] * n
    for i in range(first, n):
        tr = smoothed_tr[i]
        if tr is None or tr == 0:
            continue
        pdi = 100.0 * float(smoothed_plus[i]) / tr
        mdi = 100.0 * float(smoothed_minus[i]) / tr
        denominator = pdi + mdi
        if denominator:
            dx[i] = 100.0 * abs(pdi - mdi) / denominator

    seed_index = 2 * length - 1
    if seed_index >= n or any(v is None for v in dx[first:seed_index + 1]):
        return result
    result[seed_index] = sum(float(v) for v in dx[first:seed_index + 1]) / length
    for i in range(seed_index + 1, n):
        if dx[i] is not None and result[i - 1] is not None:
            result[i] = ((float(result[i - 1]) * (length - 1)) + float(dx[i])) / length
    return result


def detect_sqzmom_signal(candles: list[Candle]) -> tuple[str | None, list[str] | None, str | None]:
    histogram = sqzmom_histogram(candles)
    colors = histogram_colors(histogram)
    latest_color = colors[-1] if colors else None
    last_three = colors[-3:]
    if len(last_three) != 3 or any(color is None for color in last_three):
        return None, None, latest_color
    pattern = [str(color) for color in last_three]
    return sqzmom_direction_from_colors(last_three), pattern, latest_color



def ema(values: list[float], length: int) -> list[float | None]:
    """Recursive EMA seeded with the first source value."""
    out: list[float | None] = [None] * len(values)
    if not values:
        return out
    alpha = 2.0 / (length + 1.0)
    previous = values[0]
    out[0] = previous
    for i in range(1, len(values)):
        previous = alpha * values[i] + (1.0 - alpha) * previous
        out[i] = previous
    return out


# ---------------------------------------------------------------------------
# Trend-exhaustion filter (15m, closed candles only)
# ---------------------------------------------------------------------------
EXHAUSTION_RSI_LENGTH = 14
EXHAUSTION_EMA_LENGTH = 20
EXHAUSTION_ATR_LENGTH = 14
EXHAUSTION_LOOKBACK = 30
EXHAUSTION_PIVOT_LEFT = 3
EXHAUSTION_PIVOT_RIGHT = 3
EXHAUSTION_MAX_PIVOT_AGE = 6
EXHAUSTION_ATR_DISTANCE = 1.5


def rsi_values(closes: list[float], length: int = EXHAUSTION_RSI_LENGTH) -> list[float | None]:
    out: list[float | None] = [None] * len(closes)
    if len(closes) <= length:
        return out
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    avg_gain = sum(gains[:length]) / length
    avg_loss = sum(losses[:length]) / length
    out[length] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(length + 1, len(closes)):
        avg_gain = ((avg_gain * (length - 1)) + gains[i - 1]) / length
        avg_loss = ((avg_loss * (length - 1)) + losses[i - 1]) / length
        out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def atr_values(candles: list[Candle], length: int = EXHAUSTION_ATR_LENGTH) -> list[float | None]:
    out: list[float | None] = [None] * len(candles)
    if len(candles) < length:
        return out
    true_ranges = []
    for i, candle in enumerate(candles):
        previous_close = candles[i - 1].close if i else candle.close
        true_ranges.append(max(candle.high - candle.low,
                               abs(candle.high - previous_close),
                               abs(candle.low - previous_close)))
    current = sum(true_ranges[:length]) / length
    out[length - 1] = current
    for i in range(length, len(candles)):
        current = ((current * (length - 1)) + true_ranges[i]) / length
        out[i] = current
    return out


def _confirmed_pivots(values: list[float], left: int, right: int,
                      start: int, end: int, highest: bool) -> list[int]:
    pivots: list[int] = []
    for i in range(max(start, left), min(end, len(values) - right - 1) + 1):
        window = values[i-left:i+right+1]
        center = values[i]
        if highest:
            valid = center == max(window) and any(center > v for j, v in enumerate(window) if j != left)
        else:
            valid = center == min(window) and any(center < v for j, v in enumerate(window) if j != left)
        if valid:
            pivots.append(i)
    return pivots


def exhaustion_blocks_signal(candles: list[Candle], direction: str) -> bool:
    """True only when overextension and opposing confirmed RSI divergence coincide."""
    if direction not in ("BUY", "SELL") or len(candles) < 60:
        return False
    closes = [c.close for c in candles]
    ema_series = ema(closes, EXHAUSTION_EMA_LENGTH)
    atr_series = atr_values(candles)
    rsi_series = rsi_values(closes)
    last_ema, last_atr = ema_series[-1], atr_series[-1]
    if last_ema is None or last_atr is None or last_atr <= 0:
        return False
    distance = closes[-1] - float(last_ema)
    overextended = (distance >= EXHAUSTION_ATR_DISTANCE * float(last_atr)
                    if direction == "BUY" else
                    distance <= -EXHAUSTION_ATR_DISTANCE * float(last_atr))
    if not overextended:
        return False

    end = len(candles) - EXHAUSTION_PIVOT_RIGHT - 1
    start = max(EXHAUSTION_PIVOT_LEFT, len(candles) - EXHAUSTION_LOOKBACK)
    price_values = [c.high for c in candles] if direction == "BUY" else [c.low for c in candles]
    pivots = _confirmed_pivots(price_values, EXHAUSTION_PIVOT_LEFT,
                               EXHAUSTION_PIVOT_RIGHT, start, end,
                               highest=(direction == "BUY"))
    # The newest pivot must be recent and RSI must have a value at both pivots.
    pivots = [i for i in pivots if rsi_series[i] is not None]
    if len(pivots) < 2 or (len(candles) - 1 - pivots[-1]) > EXHAUSTION_MAX_PIVOT_AGE:
        return False
    older, newer = pivots[-2], pivots[-1]
    if direction == "BUY":
        return (price_values[newer] > price_values[older]
                and float(rsi_series[newer]) < float(rsi_series[older]))
    return (price_values[newer] < price_values[older]
            and float(rsi_series[newer]) > float(rsi_series[older]))


def smma(values: list[float], length: int) -> list[float | None]:
    """TradingView/Pine RMA-style SMMA, seeded with the first SMA window."""
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    seed = sum(values[:length]) / length
    out[length - 1] = seed
    previous = seed
    for i in range(length, len(values)):
        previous = (previous * (length - 1) + values[i]) / length
        out[i] = previous
    return out


def impulse_macd_series(candles: list[Candle]) -> tuple[list[float], list[float | None]]:
    """Return aligned LazyBear Impulse MACD (MD) and SMA signal series.

    Source: hlc3; hi/lo: SMMA(34); mi: ZLEMA(hlc3, 34);
    MD = mi-hi when mi>hi, mi-lo when mi<lo, otherwise zero;
    Signal = SMA(MD, 9).
    """
    if not candles:
        return [], []
    source = [(c.high + c.low + c.close) / 3.0 for c in candles]
    hi = smma([c.high for c in candles], IMPULSE_LENGTH)
    lo = smma([c.low for c in candles], IMPULSE_LENGTH)
    ema1 = ema(source, IMPULSE_LENGTH)
    ema2 = ema([float(v) for v in ema1], IMPULSE_LENGTH)
    zlema = [2.0 * float(a) - float(b) for a, b in zip(ema1, ema2)]

    md: list[float] = []
    for i, mi in enumerate(zlema):
        if hi[i] is None or lo[i] is None:
            md.append(0.0)
        elif mi > float(hi[i]):
            md.append(mi - float(hi[i]))
        elif mi < float(lo[i]):
            md.append(mi - float(lo[i]))
        else:
            md.append(0.0)
    signal_line = sma(md, IMPULSE_SIGNAL_LENGTH)
    return md, signal_line


def impulse_direction_from_values(md: list[float], signal: list[float | None],
                                  reference_price: float) -> str | None:
    """Confirm direction from the latest MD/Signal position, not a new crossover.

    Both lines must be valid and non-zero. A touch, equality, near-equality,
    or a pair that has remained flat across the latest three points is neutral.
    """
    if len(md) < 3 or len(signal) < 3:
        return None
    md_recent = md[-3:]
    signal_recent = signal[-3:]
    if any(value is None for value in signal_recent):
        return None
    try:
        md_recent = [float(value) for value in md_recent]
        signal_recent = [float(value) for value in signal_recent]
        price = float(reference_price)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(value) for value in md_recent + signal_recent):
        return None
    if not math.isfinite(price):
        return None

    epsilon = max(abs(price) * 1e-8, 1e-12)
    md_now = md_recent[-1]
    signal_now = signal_recent[-1]
    if abs(md_now) <= epsilon or abs(signal_now) <= epsilon:
        return None

    if (max(md_recent) - min(md_recent) <= epsilon
            and max(signal_recent) - min(signal_recent) <= epsilon):
        return None

    difference = md_now - signal_now
    if difference > epsilon:
        return "BUY"
    if difference < -epsilon:
        return "SELL"
    return None


def impulse_macd_direction(candles: list[Candle]) -> str | None:
    """Latest closed-candle LazyBear Impulse MACD position-based direction."""
    if len(candles) < IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 2:
        return None
    md, signal_line = impulse_macd_series(candles)
    return impulse_direction_from_values(md, signal_line, candles[-1].close)


def symbol_macd_confirmation_direction(macd_30m_direction: str | None) -> str | None:
    """Only the symbol's latest closed 30m Impulse MACD position confirms its signal direction."""
    return macd_30m_direction if macd_30m_direction in ("BUY", "SELL") else None


def analyze_candles(sqz_candles: list[Candle], candles_15m: list[Candle],
                    btc_display_sqz_candles: list[Candle] | None = None,
                    macd_30m_candles: list[Candle] | None = None,
                    candles_5m: list[Candle] | None = None) -> dict[str, Any]:
    """Analyze closed candles: SQZMOM 15m, ADX 5m+15m, Impulse MACD 30m, exhaustion 15m."""
    candles_5m = candles_5m or []
    if len(sqz_candles) < 60 or len(candles_15m) < 60 or len(candles_5m) < 60:
        return {"reason": "insufficient_history", "sqz_count": len(sqz_candles),
                "candles_5m_count": len(candles_5m), "candles_15m_count": len(candles_15m)}
    if candle_is_stale(sqz_candles[-1], SQZ_INTERVAL_MS):
        return {"reason": "stale_candles", "timeframe": SQZ_TIMEFRAME,
                "candle_time": sqz_candles[-1].time}
    if candle_is_stale(candles_5m[-1], 5 * 60 * 1000):
        return {"reason": "stale_candles", "timeframe": "5m",
                "candle_time": candles_5m[-1].time}
    if candle_is_stale(candles_15m[-1], INTERVAL_15M_MS):
        return {"reason": "stale_candles", "timeframe": TF_15M,
                "candle_time": candles_15m[-1].time}
    if not macd_30m_candles or len(macd_30m_candles) < IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 2:
        return {"reason": "insufficient_history", "timeframe": MACD_TIMEFRAME,
                "macd_30m_count": len(macd_30m_candles or [])}
    if candle_is_stale(macd_30m_candles[-1], MACD_INTERVAL_MS):
        return {"reason": "stale_candles", "timeframe": MACD_TIMEFRAME,
                "candle_time": macd_30m_candles[-1].time}

    sqz_direction, pattern, last_sqz_color = detect_sqzmom_signal(sqz_candles)
    adx_5m_series = adx_values(candles_5m)
    last_adx_5m = adx_5m_series[-1] if adx_5m_series else None
    adx_15m_series = adx_values(candles_15m)
    last_adx_15m = adx_15m_series[-1] if adx_15m_series else None
    adx_5m_confirmed = last_adx_5m is not None and last_adx_5m > ADX_MINIMUM
    adx_15m_confirmed = last_adx_15m is not None and last_adx_15m > ADX_MINIMUM
    adx_confirmed = adx_5m_confirmed and adx_15m_confirmed

    # Only the symbol's 30m Impulse MACD confirms direction. Shorter timeframe values are diagnostic.
    macd_5m_direction = impulse_macd_direction(candles_5m)
    macd_15m_direction = impulse_macd_direction(candles_15m)
    macd_30m_direction = impulse_macd_direction(macd_30m_candles)
    macd_confirmed_direction = symbol_macd_confirmation_direction(macd_30m_direction)
    macd_confirmed = macd_confirmed_direction in ("BUY", "SELL")
    confirmed_direction = (
        sqz_direction if adx_confirmed and macd_confirmed
        and sqz_direction == macd_confirmed_direction else None
    )

    exhaustion_blocked = bool(
        confirmed_direction and exhaustion_blocks_signal(candles_15m, confirmed_direction)
    )
    if exhaustion_blocked:
        confirmed_direction = None

    btc_sqz_15m_color = "N/A"
    if btc_display_sqz_candles:
        display_hist = histogram_colors(sqzmom_histogram(btc_display_sqz_candles))
        btc_sqz_15m_color = display_hist[-1] if display_hist and display_hist[-1] else "N/A"

    return {
        "reason": "signal" if confirmed_direction else "no_signal",
        "direction": confirmed_direction,
        "sqzmom_direction": sqz_direction,
        "sqzmom_pattern": pattern,
        "last_sqzmom_color": last_sqz_color or "N/A",
        "last_sqzmom_5m_color": last_sqz_color or "N/A",
        "last_sqzmom_15m_color": btc_sqz_15m_color,
        "adx_5m": round(last_adx_5m, 4) if last_adx_5m is not None else None,
        "adx_15m": round(last_adx_15m, 4) if last_adx_15m is not None else None,
        "adx_5m_confirmed": adx_5m_confirmed,
        "adx_15m_confirmed": adx_15m_confirmed,
        "adx_confirmed": adx_confirmed,
        "macd_5m_direction": macd_5m_direction or "N/A",
        "macd_15m_direction": macd_15m_direction or "N/A",
        "macd_30m_direction": macd_30m_direction or "N/A",
        "macd_confirmed": macd_confirmed,
        "exhaustion_blocked": exhaustion_blocked,
        "candle_time": candles_15m[-1].time,
        "sqz_candle_time": sqz_candles[-1].time,
        "change1h": change_1h(candles_15m),
    }


def analyze_market(symbol: str, is_btc: bool = False) -> tuple[str, dict[str, Any]]:
    try:
        candles_5m = fetch_candles(symbol, "5m", 5 * 60 * 1000)
        candles_15m = fetch_candles(symbol, TF_15M, INTERVAL_15M_MS)
        sqz_15m = candles_15m
        macd_30m = fetch_candles(symbol, MACD_TIMEFRAME, MACD_INTERVAL_MS)
        btc_sqz_15m = candles_15m if is_btc else None
        result = analyze_candles(sqz_15m, candles_15m, btc_sqz_15m, macd_30m, candles_5m)
        if is_btc:
            # Additional BTC Impulse MACD timeframes are report-only: failures never gate signals.
            result["macd_5m_direction"] = impulse_macd_direction(candles_5m) or "N/A"
            result["macd_15m_direction"] = impulse_macd_direction(candles_15m) or "N/A"
            for timeframe, interval_ms in BTC_MACD_REPORT_INTERVALS.items():
                if timeframe == "15m":
                    candles = candles_15m
                elif timeframe == "5m":
                    candles = candles_5m
                else:
                    try:
                        candles = fetch_candles(symbol, timeframe, interval_ms)
                    except Exception as exc:
                        LOG.warning("BTC Impulse MACD %s report value unavailable: %s", timeframe, exc)
                        candles = []
                result[f"macd_{timeframe}_direction"] = impulse_macd_direction(candles) or "N/A"
        return symbol, result
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Scanner 7.1 reporting-only BTC indicators (does not feed signal generation)
# ---------------------------------------------------------------------------
def fetch_btc_reporting_indicators() -> dict[str, Any]:
    """Fetch BTC 1h RSI and TradingView Technical Ratings (All) for display only."""
    columns = ["RSI|60"] + [
        "Recommend.All" if not suffix else f"Recommend.All|{suffix}"
        for suffix in TV_INTERVAL_COLUMNS.values()
    ]
    result: dict[str, Any] = {"rsi_1h": None, "ratings": {key: None for key in TV_INTERVAL_COLUMNS}}
    # Kraken's BTC spot ticker is the TradingView reference for the BTC market rating.
    for ticker in ("KRAKEN:XBTUSD", "KRAKEN:BTCUSD"):
        try:
            response = SESSION.post(
                TV_SCAN_URL,
                json={"symbols": {"tickers": [ticker]}, "columns": columns},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else []
            if not rows:
                continue
            values = rows[0].get("d", [])
            if values and values[0] is not None:
                result["rsi_1h"] = float(values[0])
            for index, timeframe in enumerate(TV_INTERVAL_COLUMNS, start=1):
                value = values[index] if index < len(values) else None
                if value is None:
                    continue
                score = float(value)
                result["ratings"][timeframe] = (
                    "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL"
                )
            return result
        except Exception as exc:
            LOG.warning("TradingView BTC reporting indicators unavailable for %s: %s", ticker, exc)
    return result


def unanimous_rating_direction(indicators: dict[str, Any] | None) -> str | None:
    """Return BUY/SELL only when BTC Technical Ratings agree on 5m, 15m, 1h and 4h.

    The 1d rating remains report-only and is deliberately excluded from this gate.
    """
    if not isinstance(indicators, dict):
        return None
    ratings = indicators.get("ratings")
    if not isinstance(ratings, dict):
        return None
    required_timeframes = ("5m", "15m", "1h", "4h")
    values = [ratings.get(timeframe) for timeframe in required_timeframes]
    if any(value not in ("BULLISH", "BEARISH") for value in values):
        return None
    if len(set(values)) != 1:
        return None
    return "BUY" if values[0] == "BULLISH" else "SELL"


def unanimous_btc_macd_direction(data: dict[str, Any] | None) -> str | None:
    """Return BTC's 30m closed-candle Impulse MACD position for the global signal gate."""
    if not isinstance(data, dict):
        return None
    direction = data.get("macd_30m_direction")
    return direction if direction in ("BUY", "SELL") else None


def filter_signals_by_direction(
    items: list[dict[str, Any]], direction: str | None
) -> list[dict[str, Any]]:
    """Reporting-only filter; the underlying signal engine is not modified."""
    if direction not in ("BUY", "SELL"):
        return []
    return [item for item in items if item.get("direction") == direction]


def top_daily_mover_rows(
    tickers: dict[str, dict], symbols: list[str], changes_1h: dict[str, float | None],
    direction: str, limit: int = 10,
) -> list[dict[str, Any]]:
    rows = []
    for symbol in symbols:
        daily = ticker_change_24h(tickers.get(symbol))
        if daily is not None and ((direction == "BUY" and daily > 0) or
                                  (direction == "SELL" and daily < 0)):
            rows.append({"symbol": symbol, "change24h": daily,
                         "change1h": changes_1h.get(symbol)})
    if direction == "BUY":
        rows.sort(key=lambda row: row["change24h"], reverse=True)
    elif direction == "SELL":
        rows.sort(key=lambda row: row["change24h"])
    else:
        return []
    return rows[:limit]


def btc_reporting_lines(indicators: dict[str, Any]) -> list[str]:
    rsi = indicators.get("rsi_1h")
    lines = ["BTC INDICATORS",
             f"RSI 1h: {float(rsi):.2f}" if rsi is not None else "RSI 1h: N/A",
             "Technical Ratings (All):"]
    ratings = indicators.get("ratings", {})
    for timeframe in TV_INTERVAL_COLUMNS:
        lines.append(f"{timeframe}: {ratings.get(timeframe) or 'N/A'}")
    return lines


def top_mover_report_lines(movers: list[dict[str, Any]], direction: str | None) -> list[str]:
    if not direction:
        return []
    lines = ["", f"TOP 10 KRAKEN FUTURES | {direction} BIAS"]
    if movers:
        for row in movers:
            icon = "🟢" if direction == "BUY" else "🔴"
            lines.append(f"{icon} {row['symbol']} | 24h: {fmt_pct(row['change24h'])} | 1h: {fmt_pct(row['change1h'])}")
    else:
        lines.append("No eligible daily movers with available price data.")
    return lines


# ---------------------------------------------------------------------------
# Price-change data and report formatting
# ---------------------------------------------------------------------------
def ticker_change_24h(ticker: dict | None) -> float | None:
    if not ticker:
        return None
    try:
        value = ticker.get("change24h")
        if value is not None:
            return float(value)
        last = ticker.get("last")
        open24 = ticker.get("open24h")
        if last is not None and open24 not in (None, 0, "0"):
            return (float(last) / float(open24) - 1.0) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def change_1h(candles: list[Candle]) -> float | None:
    """Last closed 15m close versus the close exactly four candles earlier."""
    if len(candles) < 5:
        return None
    last_five = candles[-5:]
    if any(last_five[i].time - last_five[i - 1].time != INTERVAL_15M_MS for i in range(1, 5)):
        return None
    reference, latest = last_five[0].close, last_five[-1].close
    if reference == 0:
        return None
    return (latest / reference - 1.0) * 100.0


def fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def signal_line(item: dict[str, Any], prefix: str = "") -> str:
    direction = item["direction"]
    icon = "🟢" if direction == "BUY" else "🔴"
    adx_5m = item.get("adx_5m")
    adx_15m = item.get("adx_15m")
    adx_5m_text = "N/A" if adx_5m is None else f"{float(adx_5m):.2f}"
    adx_15m_text = "N/A" if adx_15m is None else f"{float(adx_15m):.2f}"
    return (f"{prefix}{icon} {item['symbol']} | {direction} | ADX 5m/15m: {adx_5m_text}/{adx_15m_text} | "
            f"24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")


def btc_status_line(symbol: str, data: dict[str, Any]) -> str:
    return (
        f"BTC: {symbol} | NO CONFIRMED SIGNAL | "
        f"SQZMOM 15m latest histogram color: {data.get('last_sqzmom_15m_color', 'N/A')}"
    )


def btc_macd_report_line(data: dict[str, Any]) -> str:
    return (
        "BTC Impulse MACD (1d/4h/1h/30m/15m/5m; only 30m is a signal gate): "
        f"{data.get('macd_1d_direction', 'N/A')}/{data.get('macd_4h_direction', 'N/A')}/"
        f"{data.get('macd_1h_direction', 'N/A')}/{data.get('macd_30m_direction', 'N/A')}/"
        f"{data.get('macd_15m_direction', 'N/A')}/{data.get('macd_5m_direction', 'N/A')}"
    )


def sort_signals(items: list[dict[str, Any]], priority_direction: str) -> list[dict[str, Any]]:
    """Aligned direction first; BUY strongest gain and SELL largest drop first."""
    def rank(item: dict[str, Any]) -> tuple[int, int, int, float]:
        direction = item["direction"]
        value = item.get("change24h")
        aligned_rank = 0 if priority_direction in ("BUY", "SELL") and direction == priority_direction else 1
        direction_rank = 0 if direction == "BUY" else 1
        missing_rank = 1 if value is None else 0
        if value is None:
            movement_rank = 0.0
        elif direction == "BUY":
            movement_rank = -float(value)  # greatest positive change first
        else:
            movement_rank = float(value)   # most negative change first
        return aligned_rank, direction_rank, missing_rank, movement_rank
    return sorted(items, key=rank)



def build_report(btc_symbol: str, btc_data: dict[str, Any], btc_ticker: dict | None,
                 alt_items: list[dict[str, Any]], indicators: dict[str, Any] | None = None,
                 movers: list[dict[str, Any]] | None = None, mover_direction: str | None = None,
                 opposite_movers: list[dict[str, Any]] | None = None) -> str:
    lines = ["Scanner 7.94 | Kraken Futures | SQZMOM 15m + ADX 5m/15m + Impulse MACD 30m (34,9) + BTC Impulse MACD 30m global gate + Exhaustion 15m"]
    btc_direction = btc_data.get("direction")
    if btc_direction in ("BUY", "SELL"):
        btc_item = {
            "symbol": btc_symbol,
            "direction": btc_direction,
            "change24h": ticker_change_24h(btc_ticker),
            "change1h": btc_data.get("change1h"),
            "adx_5m": btc_data.get("adx_5m"),
            "adx_15m": btc_data.get("adx_15m"),
        }
        # When BTC has a confirmed signal, show only its signal in the BTC section.
        lines.append(signal_line(btc_item, prefix="BTC: "))
        priority_direction = btc_direction
    else:
        # With no BTC signal, display the latest SQZMOM color and BTC Impulse MACD states.
        lines.append(btc_status_line(btc_symbol, btc_data))
        priority_direction = unanimous_btc_macd_direction(btc_data)

    # Always report BTC Impulse MACD on all requested timeframes, whether BTC itself signals or not.
    lines.append(btc_macd_report_line(btc_data))

    # BTC-only informational indicators are placed immediately after BTC status/signal.
    if indicators is not None:
        lines.extend([""] + btc_reporting_lines(indicators))

    # Only signals that passed the global BTC direction gate are supplied here.
    # The aligned group is sorted by the existing movement-based ranking.
    ordered = sort_signals(alt_items, priority_direction)
    if ordered:
        lines.extend(signal_line(item) for item in ordered)
    else:
        lines.append("No confirmed altcoin signals.")
    lines.extend(top_mover_report_lines(movers or [], mover_direction))
    opposite_direction = ("SELL" if mover_direction == "BUY" else
                          "BUY" if mover_direction == "SELL" else None)
    lines.extend(top_mover_report_lines(opposite_movers or [], opposite_direction))
    return "\n".join(lines)

def stale_data_report(stale_symbols: list[str]) -> str:
    shown = ", ".join(stale_symbols[:20])
    if len(stale_symbols) > 20:
        shown += f", and {len(stale_symbols) - 20} more"
    return (
        "Scanner 7.94 | DATA DELAY - SIGNALS WITHHELD\n"
        "No BUY or SELL signals are being reported because the latest closed "
        "15-minute SQZMOM, 5-minute/15-minute ADX, 15-minute exhaustion, or 30-minute Impulse MACD candle data is more than one full candle "
        "behind the latest expected closed candle.\n"
        f"Delayed symbols: {shown}\n"
        "Scanning will resume when candle data is current."
    )


# ---------------------------------------------------------------------------
# State and Telegram
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"schema_version": 794, STATE_KEY: {
            "last_stale_fingerprint": None,
            "signal_cooldowns_until": {},
        }}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read state file {STATE_PATH}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    data = state.setdefault(STATE_KEY, {})
    data.setdefault("last_stale_fingerprint", None)
    data.setdefault("signal_cooldowns_until", {})
    if not isinstance(data["signal_cooldowns_until"], dict):
        data["signal_cooldowns_until"] = {}
    state["schema_version"] = 794
    return state


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def send_telegram(message: str) -> bool:
    """Return True only when Telegram confirms delivery of every message chunk."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram secrets are not configured; no delivery confirmed")
        LOG.info("REPORT NOT SENT\n%s", message)
        return False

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

    try:
        for chunk in chunks:
            response = SESSION.post(url, json={
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }, timeout=25)
            response.raise_for_status()
            result = response.json()
            if not result.get("ok"):
                raise RuntimeError(f"Telegram rejected message: {result}")
    except Exception as exc:
        LOG.error("Telegram delivery was not confirmed: %s", exc)
        return False
    return True


def _draw_candles(ax, candles: list[Candle], start_index: int = 0) -> None:
    """Draw simple OHLC candles without requiring mplfinance."""
    from matplotlib.patches import Rectangle

    for index, candle in enumerate(candles, start=start_index):
        rising = candle.close >= candle.open
        color = "#26A69A" if rising else "#EF5350"
        ax.vlines(index, candle.low, candle.high, color=color, linewidth=1.0, zorder=2)
        body_low = min(candle.open, candle.close)
        body_height = abs(candle.close - candle.open)
        if body_height == 0:
            body_height = max(abs(candle.close) * 0.00005, 1e-8)
        ax.add_patch(Rectangle((index - 0.32, body_low), 0.64, body_height,
                               facecolor=color, edgecolor=color, linewidth=0.8, zorder=3))


def _format_chart_time_axis(ax, candles: list[Candle]) -> None:
    count = len(candles)
    if not count:
        return
    tick_count = min(8, count)
    positions = sorted(set(round(i * (count - 1) / max(tick_count - 1, 1))
                           for i in range(tick_count)))
    labels = [datetime.fromtimestamp(candles[pos].time / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")
              for pos in positions]
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_xlim(-1, count)


def create_btc_chart_images(btc_symbol: str, output_dir: str) -> tuple[str, str]:
    """Create BTC 30m+Impulse MACD and 1h+RSI charts from the latest 50 closed candles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candles_30m_all = fetch_candles(btc_symbol, "30m", 30 * 60 * 1000)
    candles_1h_all = fetch_candles(btc_symbol, "1h", 60 * 60 * 1000)
    warmup_needed = max(IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 20, EXHAUSTION_RSI_LENGTH + 20)
    if len(candles_30m_all) < warmup_needed or len(candles_1h_all) < warmup_needed:
        raise RuntimeError(
            f"Insufficient closed BTC chart history (30m={len(candles_30m_all)}, 1h={len(candles_1h_all)})"
        )

    # Calculate indicators on the full fetched history, then display the last 50 bars.
    visible_30m = candles_30m_all[-50:]
    visible_1h = candles_1h_all[-50:]
    macd_all, macd_signal_all = impulse_macd_series(candles_30m_all)
    macd_values = macd_all[-50:]
    macd_signal_values = macd_signal_all[-50:]
    if len(macd_values) != 50 or len(macd_signal_values) != 50 or any(v is None for v in macd_signal_values):
        raise RuntimeError("Could not calculate 50 complete BTC Impulse MACD points")

    rsi_all = rsi_values([c.close for c in candles_1h_all], EXHAUSTION_RSI_LENGTH)
    valid_rsi = [float(value) for value in rsi_all if value is not None]
    rsi_ema_valid = ema(valid_rsi, 9)
    rsi_signal_all: list[float | None] = [None] * (len(rsi_all) - len(valid_rsi)) + rsi_ema_valid
    rsi_values_visible = rsi_all[-50:]
    rsi_signal_visible = rsi_signal_all[-50:]
    if len(rsi_values_visible) != 50 or any(v is None for v in rsi_values_visible) or any(v is None for v in rsi_signal_visible):
        raise RuntimeError("Could not calculate 50 complete BTC RSI and RSI-signal points")

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22})

    # Chart 1: 50 closed 30m BTC candles with Impulse MACD and its signal line.
    fig, (price_ax, macd_ax) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.25]}, constrained_layout=True
    )
    _draw_candles(price_ax, visible_30m)
    price_ax.set_title(f"{btc_symbol} | 30-minute | Last 50 closed candles", fontsize=13, weight="bold")
    price_ax.set_ylabel("Price (USD)")
    price_ax.grid(True, alpha=0.2)
    x30 = list(range(50))
    macd_ax.plot(x30, macd_values, color="#2962FF", linewidth=1.5, label="MD")
    macd_ax.plot(x30, macd_signal_values, color="#FF6D00", linewidth=1.5, label="Signal")
    macd_ax.axhline(0, color="#888888", linewidth=0.8, alpha=0.8)
    macd_ax.set_ylabel("Impulse MD")
    macd_ax.legend(loc="upper left", ncol=2, frameon=False)
    _format_chart_time_axis(macd_ax, visible_30m)
    path_30m = str(Path(output_dir) / "btc_30m_macd.png")
    fig.savefig(path_30m, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: 50 closed 1h BTC candles with RSI(14) and its EMA(9) signal line.
    fig, (price_ax, rsi_ax) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.25]}, constrained_layout=True
    )
    _draw_candles(price_ax, visible_1h)
    price_ax.set_title(f"{btc_symbol} | 1-hour | Last 50 closed candles", fontsize=13, weight="bold")
    price_ax.set_ylabel("Price (USD)")
    price_ax.grid(True, alpha=0.2)
    x1h = list(range(50))
    rsi_ax.plot(x1h, [float(v) for v in rsi_values_visible], color="#7E57C2", linewidth=1.6, label="RSI (14)")
    rsi_ax.plot(x1h, [float(v) for v in rsi_signal_visible], color="#FBC02D", linewidth=1.5, label="RSI Signal (EMA 9)")
    rsi_ax.axhline(70, color="#EF5350", linestyle="--", linewidth=0.8, alpha=0.8)
    rsi_ax.axhline(50, color="#888888", linestyle=":", linewidth=0.8, alpha=0.8)
    rsi_ax.axhline(30, color="#26A69A", linestyle="--", linewidth=0.8, alpha=0.8)
    rsi_ax.set_ylim(0, 100)
    rsi_ax.set_ylabel("RSI")
    rsi_ax.legend(loc="upper left", ncol=2, frameon=False)
    _format_chart_time_axis(rsi_ax, visible_1h)
    path_1h = str(Path(output_dir) / "btc_1h_rsi.png")
    fig.savefig(path_1h, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path_30m, path_1h


def send_telegram_with_charts(message: str, chart_paths: tuple[str, str]) -> bool:
    """Send report text, then both PNG charts; retry transient photo failures."""
    if len(chart_paths) != 2:
        LOG.error("Expected exactly two BTC charts, received %d", len(chart_paths))
        return False

    # Validate both images before sending the report so a missing/corrupt chart
    # cannot result in a text-only report being mistaken for a complete delivery.
    for path in chart_paths:
        try:
            file_path = Path(path)
            if not file_path.is_file() or file_path.stat().st_size < 1000:
                raise RuntimeError("file missing or unexpectedly small")
            with file_path.open("rb") as handle:
                if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError("file is not a valid PNG")
            LOG.info("BTC chart ready: %s (%d bytes)", file_path.name, file_path.stat().st_size)
        except Exception as exc:
            LOG.error("BTC chart validation failed for %s: %s", path, exc)
            return False

    if not send_telegram(message):
        return False
    LOG.info("Telegram text report delivery confirmed")

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.error("Telegram credentials unavailable while sending BTC charts")
        return False

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    captions = (
        "BTC 30m | 50 closed candles + Impulse MACD (34,9) and Signal",
        "BTC 1h | 50 closed candles + RSI(14) and RSI Signal (EMA 9)",
    )
    for path, caption in zip(chart_paths, captions):
        delivered = False
        last_error: Exception | None = None
        # Re-open the file for every attempt; requests consumes the stream.
        for attempt in range(1, 3):
            try:
                with open(path, "rb") as image_file:
                    response = SESSION.post(
                        url,
                        data={"chat_id": chat_id, "caption": caption},
                        files={"photo": (Path(path).name, image_file, "image/png")},
                        timeout=90,
                    )
                response.raise_for_status()
                result = response.json()
                if not result.get("ok"):
                    raise RuntimeError(f"Telegram API returned ok=false: {result}")
                LOG.info("Telegram photo delivery confirmed: %s", Path(path).name)
                delivered = True
                break
            except Exception as exc:
                last_error = exc
                LOG.warning(
                    "Telegram photo attempt %d/2 failed for %s: %s",
                    attempt, Path(path).name, exc,
                )
                if attempt == 1:
                    time.sleep(2)
        if not delivered:
            LOG.error(
                "Telegram report text may be delivered, but photo delivery failed for %s: %s",
                path, last_error,
            )
            return False
    LOG.info("Telegram report and both BTC chart photos delivered successfully")
    return True


def _active_signal_cooldowns(cooldowns: dict[str, Any], now_ms: int) -> dict[str, int]:
    """Return only unexpired per-symbol cooldowns, normalizing persisted values."""
    active: dict[str, int] = {}
    for symbol, until in cooldowns.items():
        try:
            expiry = int(until)
        except (TypeError, ValueError, OverflowError):
            continue
        if expiry > now_ms:
            active[str(symbol).upper()] = expiry
    return active


def _filter_signals_by_cooldown(
    items: list[dict[str, Any]], cooldowns: dict[str, int]
) -> list[dict[str, Any]]:
    """BUY and SELL share the same cooldown key for each symbol."""
    return [item for item in items if str(item.get("symbol", "")).upper() not in cooldowns]


def run() -> int:
    state = load_state()
    scanner_state = state[STATE_KEY]
    # One-hour cooldowns are shared by BUY and SELL for each symbol.
    now_ms = int(time.time() * 1000)
    cooldowns = _active_signal_cooldowns(
        scanner_state.get("signal_cooldowns_until", {}), now_ms
    )

    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({str(item.get("symbol", "")).upper() for item in instruments if item.get("symbol")})
    btc_symbol = pick_btc_symbol(instruments)
    btc_reporting_indicators = fetch_btc_reporting_indicators()

    # BTC is always evaluated first and is the direction-priority reference.
    btc_name, btc_data = analyze_market(btc_symbol, is_btc=True)
    if btc_name != btc_symbol:
        raise RuntimeError("BTC analysis returned an unexpected symbol")
    if btc_data.get("reason") == "stale_candles":
        stale_symbols = [btc_symbol]
        fingerprint = ",".join(stale_symbols)
        if scanner_state.get("last_stale_fingerprint") != fingerprint:
            send_telegram(stale_data_report(stale_symbols))
        scanner_state["last_stale_fingerprint"] = fingerprint
        save_state(state)
        LOG.warning("Signals withheld: stale BTC indicator data")
        return 0
    if btc_data.get("reason") in {"fetch_or_analysis_error", "insufficient_history"}:
        message = (
            "Scanner 7.94 | DATA UNAVAILABLE - SIGNALS WITHHELD\n"
            "BTC 15-minute SQZMOM, 5-minute/15-minute ADX, 15-minute exhaustion, and 30-minute Impulse MACD (34,9) data could not be verified. "
            "No BUY or SELL signals are being reported."
        )
        send_telegram(message)
        LOG.error("Signals withheld: BTC data unavailable: %s", btc_data)
        return 0

    alt_symbols = [symbol for symbol in symbols if symbol != btc_symbol]
    analysis_results: list[tuple[str, dict[str, Any]]] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(analyze_market, symbol, False): symbol for symbol in alt_symbols}
        for future in as_completed(futures):
            symbol, data = future.result()
            analysis_results.append((symbol, data))

    # Fail closed globally if any scanned symbol's 15m SQZMOM, 5m/15m ADX, 15m exhaustion,
    # or 30m Impulse MACD candle is more than one full candle behind.
    stale_symbols = sorted(
        symbol for symbol, data in analysis_results
        if data.get("reason") == "stale_candles"
    )
    if stale_symbols:
        fingerprint = ",".join(stale_symbols)
        if scanner_state.get("last_stale_fingerprint") != fingerprint:
            send_telegram(stale_data_report(stale_symbols))
        scanner_state["last_stale_fingerprint"] = fingerprint
        save_state(state)
        LOG.warning("Signals withheld: stale 15m SQZMOM, 5m/15m ADX, 15m exhaustion, or 30m Impulse MACD candle data for %s", fingerprint)
        return 0

    # Fresh data restored: permit a future stale incident to generate a notice.
    scanner_state["last_stale_fingerprint"] = None

    detected_alt_signals: list[dict[str, Any]] = []
    for symbol, data in analysis_results:
        if data.get("reason") == "fetch_or_analysis_error":
            errors += 1
            continue
        if data.get("reason") != "signal":
            continue
        candle_time = int(data["candle_time"])
        detected_alt_signals.append({
            "symbol": symbol,
            "direction": data["direction"],
            "change24h": ticker_change_24h(tickers.get(symbol)),
            "change1h": data.get("change1h"),
            "adx_5m": data.get("adx_5m"),
            "adx_15m": data.get("adx_15m"),
            "candle_time": candle_time,
        })

    # FINAL GLOBAL BTC GATE: BTC 30m Impulse MACD alone sets the permitted signal direction.
    # Technical Ratings are report-only and never participate in signal filtering.
    btc_macd_direction = unanimous_btc_macd_direction(btc_data)
    report_direction = btc_macd_direction
    aligned_alt_signals = filter_signals_by_direction(detected_alt_signals, report_direction)

    # Keep the existing per-symbol, shared BUY/SELL cooldown behavior.
    btc_has_signal = btc_data.get("direction") in ("BUY", "SELL")
    btc_signal_aligned = btc_has_signal and btc_data.get("direction") == report_direction
    btc_signal_allowed = (
        report_direction in ("BUY", "SELL")
        and btc_signal_aligned
        and btc_symbol.upper() not in cooldowns
    )
    eligible_alt_signals = _filter_signals_by_cooldown(aligned_alt_signals, cooldowns)
    should_report = report_direction in ("BUY", "SELL") and (
        btc_signal_allowed or bool(eligible_alt_signals)
    )

    if should_report:
        # Never expose a BTC signal that is suppressed by its existing cooldown.
        btc_report_data = btc_data
        if btc_has_signal and not btc_signal_allowed:
            btc_report_data = dict(btc_data)
            btc_report_data["direction"] = None

        one_hour_changes = {symbol: data.get("change1h") for symbol, data in analysis_results}
        one_hour_changes[btc_symbol] = btc_data.get("change1h")
        opposite_direction = "SELL" if report_direction == "BUY" else "BUY"
        mover_rows = top_daily_mover_rows(
            tickers, symbols, one_hour_changes, report_direction, 10
        )
        opposite_mover_rows = top_daily_mover_rows(
            tickers, symbols, one_hour_changes, opposite_direction, 10
        )
        message = build_report(
            btc_symbol, btc_report_data, tickers.get(btc_symbol), eligible_alt_signals,
            indicators=btc_reporting_indicators, movers=mover_rows,
            mover_direction=report_direction, opposite_movers=opposite_mover_rows,
        )
        # The two BTC charts are appended after the text report. Do not start
        # signal cooldowns unless Telegram confirms delivery of text and both images.
        try:
            with tempfile.TemporaryDirectory(prefix="scanner794_btc_charts_") as chart_dir:
                chart_paths = create_btc_chart_images(btc_symbol, chart_dir)
                report_delivered = send_telegram_with_charts(message, chart_paths)
        except Exception as exc:
            LOG.error("BTC report charts could not be generated; report not sent: %s", exc)
            report_delivered = False

        if report_delivered:
            # Timestamp only after Telegram confirms successful delivery.
            sent_at_ms = int(time.time() * 1000)
            if btc_signal_allowed:
                cooldowns[btc_symbol.upper()] = sent_at_ms + SIGNAL_COOLDOWN_MS
            for item in eligible_alt_signals:
                cooldowns[str(item["symbol"]).upper()] = sent_at_ms + SIGNAL_COOLDOWN_MS
            LOG.info(
                "REPORT_SENT direction=%s cooldown_started=%s btc_signal=%s "
                "reported_alt_signals=%s detected_alt_signals=%s daily_top_ten=%s errors=%s",
                report_direction,
                len(([btc_symbol] if btc_signal_allowed else []) +
                    [x["symbol"] for x in eligible_alt_signals]),
                btc_report_data.get("direction"), len(eligible_alt_signals),
                len(detected_alt_signals), len(mover_rows), errors,
            )
        else:
            LOG.warning("Signal report was not delivered; no new cooldown was started")
    else:
        LOG.info(
            "No report sent (btc_macd_direction=%s; cooling_symbols=%d; "
            "btc_signal=%s; aligned_alt_signals_after_cooldown=%d; errors=%d)",
            btc_macd_direction, len(cooldowns), btc_has_signal,
            len(eligible_alt_signals), errors,
        )

    scanner_state["signal_cooldowns_until"] = cooldowns
    save_state(state)
    return 0


# ---------------------------------------------------------------------------
# Small self-tests: run with `python scanner.py --self-test`.
# ---------------------------------------------------------------------------
def _self_test() -> None:
    # Shared BUY/SELL per-symbol cooldown.
    test_now = 1_000_000
    active = _active_signal_cooldowns(
        {"BTC": test_now + SIGNAL_COOLDOWN_MS, "OLD": test_now,
         "BAD": "not-a-timestamp"}, test_now
    )
    assert active == {"BTC": test_now + SIGNAL_COOLDOWN_MS}
    assert _filter_signals_by_cooldown(
        [{"symbol": "BTC", "direction": "SELL"}], {"BTC": 2}
    ) == []

    expected = {
        ("LIGHT_GREEN", "DARK_RED", "DARK_GREEN"): "SELL",
        ("DARK_RED", "LIGHT_GREEN", "DARK_GREEN"): "SELL",
        ("DARK_RED", "LIGHT_GREEN", "LIGHT_RED"): "SELL",
        ("DARK_RED", "DARK_GREEN", "LIGHT_RED"): "SELL",
        ("LIGHT_RED", "DARK_GREEN", "DARK_RED"): "BUY",
        ("DARK_GREEN", "LIGHT_RED", "DARK_RED"): "BUY",
        ("DARK_GREEN", "DARK_RED", "LIGHT_GREEN"): "BUY",
        ("DARK_RED", "DARK_GREEN", "LIGHT_GREEN"): "BUY",
    }
    for colors, direction in expected.items():
        assert sqzmom_direction_from_colors(list(colors)) == direction
    assert sqzmom_direction_from_colors(["LIGHT_RED", "LIGHT_RED", "DARK_GREEN"]) is None

    # LazyBear Impulse MACD: position-based direction; crossover is not required.
    rising_15m = [Candle(i * INTERVAL_15M_MS, 100+i, 101+i, 99+i, 100+i) for i in range(160)]
    md_test, signal_test = impulse_macd_series(rising_15m)
    assert len(md_test) == len(rising_15m) == len(signal_test)
    assert all(v is not None for v in signal_test[-50:])
    assert impulse_macd_direction(rising_15m[:20]) is None
    # BUY/SELL remain valid when the latest two points were already on that side.
    assert impulse_direction_from_values([1.0, 1.5, 2.0], [0.5, 0.75, 1.0], 100.0) == "BUY"
    assert impulse_direction_from_values([-1.0, -1.5, -2.0], [0.5, 0.75, 1.0], 100.0) == "SELL"
    # Position is decisive even without a fresh crossover in the last two points.
    assert impulse_direction_from_values([1.0, 2.0, 3.0], [0.5, 1.0, 1.5], 100.0) == "BUY"
    assert impulse_direction_from_values([-1.0, -2.0, -3.0], [0.5, 1.0, 1.5], 100.0) == "SELL"
    assert impulse_direction_from_values([0.5, 0.75, 1.0], [1.0, 1.0, 1.0], 100.0) is None
    assert impulse_direction_from_values([1.0, 2.0, 0.0], [-1.0, 0.5, 1.0], 100.0) is None
    assert impulse_direction_from_values([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], 100.0) is None
    assert impulse_direction_from_values([1.0, 2.0, 3.0], [1.0, 1.5, 3.0], 100.0) is None
    assert impulse_direction_from_values([1.0, 2.0], [0.5, 1.0], 100.0) is None
    assert impulse_direction_from_values([1.0, float("nan"), 3.0], [0.5, 1.0, 1.5], 100.0) is None

    # BTC global Impulse MACD gate: only 30m is required; 5m and 15m are ignored.
    assert unanimous_btc_macd_direction({"macd_5m_direction":"SELL", "macd_15m_direction":"SELL", "macd_30m_direction":"BUY"}) == "BUY"
    assert unanimous_btc_macd_direction({"macd_5m_direction":"BUY", "macd_15m_direction":"BUY", "macd_30m_direction":"SELL"}) == "SELL"
    assert unanimous_btc_macd_direction({"macd_5m_direction":"BUY", "macd_15m_direction":"SELL", "macd_30m_direction":"BUY"}) == "BUY"
    assert unanimous_btc_macd_direction({"macd_5m_direction":"BUY", "macd_15m_direction":"N/A", "macd_30m_direction":"SELL"}) == "SELL"
    assert unanimous_btc_macd_direction({"macd_5m_direction":"BUY", "macd_15m_direction":"BUY", "macd_30m_direction":"N/A"}) is None

    # Per-symbol Impulse MACD confirmation uses only 30m; 5m/15m diagnostics cannot gate signals.
    assert symbol_macd_confirmation_direction("BUY") == "BUY"
    assert symbol_macd_confirmation_direction("SELL") == "SELL"
    assert symbol_macd_confirmation_direction("N/A") is None

    adx_rising = [Candle(i * 5 * 60 * 1000, 100+i, 101+i, 99+i, 100+i) for i in range(80)]
    adx_flat = [Candle(i * 5 * 60 * 1000, 100, 101, 99, 100) for i in range(80)]
    assert adx_values(adx_rising)[-1] is not None and adx_values(adx_rising)[-1] > ADX_MINIMUM
    adx_rising_15m = [Candle(i * INTERVAL_15M_MS, 100+i, 101+i, 99+i, 100+i) for i in range(80)]
    adx_flat_15m = [Candle(i * INTERVAL_15M_MS, 100, 101, 99, 100) for i in range(80)]
    assert adx_values(adx_rising_15m)[-1] is not None and adx_values(adx_rising_15m)[-1] > ADX_MINIMUM
    flat_adx = adx_values(adx_flat)[-1]
    flat_adx_15m = adx_values(adx_flat_15m)[-1]
    assert flat_adx_15m is None or flat_adx_15m <= ADX_MINIMUM
    assert flat_adx is None or flat_adx <= ADX_MINIMUM

    neutral_candles_15m = [Candle(i * INTERVAL_15M_MS, 100+i*.1, 101+i*.1, 99+i*.1, 100.5+i*.1) for i in range(100)]
    assert exhaustion_blocks_signal(neutral_candles_15m, "BUY") is False
    assert exhaustion_blocks_signal(neutral_candles_15m, "SELL") is False

    # One 15m candle of lag is tolerated; two are stale.
    now = 30 * INTERVAL_15M_MS
    expected_open = 29 * INTERVAL_15M_MS
    assert not candle_is_stale(Candle(expected_open, 1, 2, 0, 1), INTERVAL_15M_MS, now)
    assert not candle_is_stale(Candle(expected_open-INTERVAL_15M_MS, 1, 2, 0, 1), INTERVAL_15M_MS, now)
    assert candle_is_stale(Candle(expected_open-2*INTERVAL_15M_MS, 1, 2, 0, 1), INTERVAL_15M_MS, now)

    ratings_buy = {"ratings":{"5m":"BULLISH","15m":"BULLISH","1h":"BULLISH","4h":"BULLISH","1d":"BEARISH"}}
    ratings_sell = {"ratings":{"5m":"BEARISH","15m":"BEARISH","1h":"BEARISH","4h":"BEARISH","1d":"BULLISH"}}
    assert unanimous_rating_direction(ratings_buy) == "BUY"
    assert unanimous_rating_direction(ratings_sell) == "SELL"
    assert unanimous_rating_direction({"ratings":{"5m":"BULLISH","15m":"BULLISH","1h":"BEARISH","4h":"BULLISH"}}) is None
    assert unanimous_rating_direction({"ratings":{"5m":"BULLISH","15m":"BULLISH","1h":"NEUTRAL","4h":"BULLISH"}}) is None

    # Technical Ratings remain independently parseable for reporting, but do not gate signals.
    assert unanimous_btc_macd_direction({"macd_5m_direction":"SELL","macd_15m_direction":"SELL","macd_30m_direction":"BUY"}) == "BUY"
    assert unanimous_btc_macd_direction({"macd_5m_direction":"BUY","macd_15m_direction":"SELL","macd_30m_direction":"SELL"}) == "SELL"
    assert unanimous_rating_direction({"ratings":{"5m":"BEARISH","15m":"BULLISH","1h":"NEUTRAL","4h":"BEARISH"}}) is None
    one_hour = [Candle(i * INTERVAL_15M_MS, 100+i, 102+i, 99+i, 100+i) for i in range(5)]
    assert abs(change_1h(one_hour) - 4.0) < 1e-9

    report = build_report("PF_XBTUSD", {
        "direction":None, "last_sqzmom_15m_color":"DARK_RED",
        "macd_1d_direction":"BUY", "macd_4h_direction":"SELL", "macd_1h_direction":"BUY",
        "macd_5m_direction":"BUY", "macd_15m_direction":"BUY", "macd_30m_direction":"SELL"
    }, None, [], indicators={"rsi_1h": 51.2, "ratings": {"5m":"BULLISH", "15m":"BEARISH", "1h":"NEUTRAL", "4h":"BULLISH", "1d":"BEARISH"}},
       movers=[{"symbol":"UP1", "change24h":5, "change1h":1}], mover_direction="BUY",
       opposite_movers=[{"symbol":"DN1", "change24h":-5, "change1h":-1}])
    assert "Scanner 7.94" in report
    assert "Technical Ratings (All):" in report
    btc_signal_report = build_report("PF_XBTUSD", {
        "direction":"BUY", "adx_5m":25, "adx_15m":26,
        "macd_1d_direction":"SELL", "macd_4h_direction":"SELL", "macd_1h_direction":"SELL",
        "macd_30m_direction":"BUY", "macd_15m_direction":"SELL", "macd_5m_direction":"SELL"
    }, None, [], indicators={"ratings": {"5m":"BEARISH", "15m":"BEARISH", "1h":"BEARISH", "4h":"BEARISH", "1d":"BEARISH"}})
    assert "BTC Impulse MACD (1d/4h/1h/30m/15m/5m; only 30m is a signal gate): SELL/SELL/SELL/BUY/SELL/SELL" in btc_signal_report
    assert "Technical Ratings (All):" in btc_signal_report
    assert "TOP 10 KRAKEN FUTURES | BUY BIAS" in report
    assert "TOP 10 KRAKEN FUTURES | SELL BIAS" in report
    assert report.index("TOP 10 KRAKEN FUTURES | BUY BIAS") < report.index("TOP 10 KRAKEN FUTURES | SELL BIAS")
    assert "SQZMOM 15m latest histogram color: DARK_RED" in report
    assert "BTC Impulse MACD (1d/4h/1h/30m/15m/5m; only 30m is a signal gate): BUY/SELL/BUY/SELL/BUY/BUY" in report
    assert "Scanner 7.94" in stale_data_report(["PF_XBTUSD"])

    rows = [
        {"symbol":"A", "direction":"BUY"},
        {"symbol":"B", "direction":"SELL"},
    ]
    assert [x["symbol"] for x in filter_signals_by_direction(rows, "BUY")] == ["A"]
    assert filter_signals_by_direction(rows, None) == []
    assert top_daily_mover_rows({"A":{"change24h":5}, "B":{"change24h":-8}},
                                ["A","B"], {"A":1.0,"B":-2.0}, "SELL")[0]["symbol"] == "B"
    assert top_daily_mover_rows({"A":{"change24h":-5}}, ["A"], {}, "BUY") == []
    print("Scanner 7.94 self-tests: OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        try:
            sys.exit(run())
        except Exception:
            LOG.exception("Scanner 7.94 failed")
            sys.exit(1)
