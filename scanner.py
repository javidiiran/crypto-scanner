#!/usr/bin/env python3
"""Scanner 7.97 — independent Kraken Futures scanner.

A closed 5m SQZMOM event enters an independent 30m pending basket for the
same symbol's closed 15m SQZMOM color confirmation. After confirmation, the
symbol's ADX 5m/15m, 30m LazyBear Impulse MACD position, and 15m exhaustion
filters are evaluated. A separate 60m RSI-fatigue basket delays overextended
signals and rechecks every post-initial filter without repeating 5m SQZMOM.
A final independent 60m basket waits for matching closed 5m and 1m Impulse
MACD line positions; earlier filters are not repeated during this final wait.
After both Impulse timeframes confirm, each signal symbol's own All Technical
Ratings on 5m/15m/30m must match its direction; BTC Technical Ratings are
informational only. BTC 30m Impulse MACD only prioritizes report order. Report numbering uses Asia/Tehran.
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
SQZ_TIMEFRAME = "5m"
TF_15M = "15m"
SQZ_INTERVAL_MS = 5 * 60 * 1000
INTERVAL_15M_MS = 15 * 60 * 1000
MACD_TIMEFRAME = "30m"
MACD_INTERVAL_MS = 30 * 60 * 1000
IMPULSE_LENGTH = 34
IMPULSE_SIGNAL_LENGTH = 9
CANDLE_LIMIT = 500
WORKERS = max(2, min(20, int(os.getenv("SCAN_WORKERS", "10"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
# New key isolates this version from earlier FVG-based Scanner 7 state.
STATE_KEY = "scanner797_independent_pending_baskets_v1"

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

from zoneinfo import ZoneInfo

REPORT_TIMEZONE = ZoneInfo("Asia/Tehran")
PENDING_15M_MS = 30 * 60 * 1000
PENDING_RSI_MS = 60 * 60 * 1000
PENDING_FINAL_IMPULSE_MS = 60 * 60 * 1000
INTERVAL_1M_MS = 60 * 1000
INTERVAL_1H_MS = 60 * 60 * 1000

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner7.97")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner7.97-BTC-Impulse-MACD-Gates/1.0", "Accept": "application/json"})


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


def zlema(values: list[float], length: int) -> list[float | None]:
    """LazyBear's published ZLEMA: EMA(src) + (EMA(src) - EMA(EMA(src)))."""
    if not values or length < 1:
        return [None] * len(values)
    ema1 = ema(values, length)
    ema2 = ema([float(value) for value in ema1], length)
    return [float(first) + (float(first) - float(second))
            for first, second in zip(ema1, ema2)]


def impulse_macd_series(candles: list[Candle]) -> tuple[list[float | None], list[float | None]]:
    """LazyBear Impulse MACD (MD) and SMA signal using the actual ZLEMA formula.

    Source: hlc3; hi/lo: SMMA(34); mi: LazyBear ZLEMA(hlc3, 34),
    defined as EMA(src) + (EMA(src) - EMA(EMA(src))).
    MD = mi-hi when mi>hi, mi-lo when mi<lo, otherwise zero;
    Signal = SMA(MD, 9).
    """
    if not candles:
        return [], []
    source = [(c.high + c.low + c.close) / 3.0 for c in candles]
    hi = smma([c.high for c in candles], IMPULSE_LENGTH)
    lo = smma([c.low for c in candles], IMPULSE_LENGTH)
    mi = zlema(source, IMPULSE_LENGTH)

    # Preserve Pine/LazyBear warm-up na values. A bar before SMMA(34)
    # exists is NOT an MD=0 neutral bar; it is unavailable data.
    md: list[float | None] = []
    for i, value in enumerate(mi):
        if value is None or hi[i] is None or lo[i] is None:
            md.append(None)
        elif value > float(hi[i]):
            md.append(value - float(hi[i]))
        elif value < float(lo[i]):
            md.append(value - float(lo[i]))
        else:
            # This is a genuine LazyBear neutral bar: ZLEMA is inside SMMA bands.
            md.append(0.0)
    # Pine ta.sma(md, 9) remains na until nine consecutive valid MD values exist.
    signal_line = sma(md, IMPULSE_SIGNAL_LENGTH)
    return md, signal_line


def impulse_macd_valid_positions(
    md: list[float | None], signal: list[float | None]
) -> list[tuple[int, str]]:
    """Return indexed valid MD/Signal positions, skipping unavailable and exact neutral bars.

    MD == 0 is the only MD-zero neutral zone produced by LazyBear's formula.
    Exact MD == Signal bars are also ignored. No epsilon/tolerance is applied.
    """
    valid: list[tuple[int, str]] = []
    for index, (md_value, signal_value) in enumerate(zip(md, signal)):
        if md_value is None or signal_value is None:
            continue
        try:
            md_number = float(md_value)
            signal_number = float(signal_value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(md_number) or not math.isfinite(signal_number):
            continue
        if md_number == 0.0 or md_number == signal_number:
            continue
        valid.append((index, "BUY" if md_number > signal_number else "SELL"))
    return valid


def impulse_macd_neutral_positions(
    md: list[float | None], signal: list[float | None]
) -> dict[str, list[int]]:
    """Return exact neutral bar indices for chart highlighting (no epsilon)."""
    zero_positions: list[int] = []
    equal_positions: list[int] = []
    for index, (md_value, signal_value) in enumerate(zip(md, signal)):
        if md_value is None or signal_value is None:
            continue
        try:
            md_number = float(md_value)
            signal_number = float(signal_value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(md_number) or not math.isfinite(signal_number):
            continue
        if md_number == 0.0:
            zero_positions.append(index)
        if md_number == signal_number:
            equal_positions.append(index)
    return {"md_zero": zero_positions, "md_equals_signal": equal_positions}


def _draw_impulse_neutral_zones(ax: Any, md: list[float],
                                signal: list[float | None]) -> None:
    """Visibly shade exact MD=0 and MD=Signal neutral runs on every Impulse chart."""
    neutral = impulse_macd_neutral_positions(md, signal)
    for key, color, label in (
        ("md_zero", "#78909C", "MD = 0 | neutral"),
        ("md_equals_signal", "#FFB74D", "MD = Signal | neutral"),
    ):
        positions = neutral[key]
        if not positions:
            continue
        runs: list[tuple[int, int]] = []
        start = previous = positions[0]
        for position in positions[1:]:
            if position == previous + 1:
                previous = position
                continue
            runs.append((start, previous))
            start = previous = position
        runs.append((start, previous))
        for run_index, (first, last) in enumerate(runs):
            ax.axvspan(first - 0.5, last + 0.5, color=color, alpha=0.20,
                       zorder=0, label=label if run_index == 0 else None)
        if key == "md_zero":
            ax.scatter(positions, [0.0] * len(positions), marker="s", s=34,
                       facecolors="none", edgecolors=color, linewidths=1.2,
                       zorder=4)
        else:
            ax.scatter(positions, [float(md[i]) for i in positions], marker="x",
                       s=38, color=color, linewidths=1.4, zorder=4)


def impulse_macd_transition_markers(
    md: list[float | None], signal: list[float | None]
) -> list[tuple[int, str]]:
    """Return every direction-change marker between consecutive valid bars."""
    valid = impulse_macd_valid_positions(md, signal)
    return [
        (valid[i][0], valid[i][1])
        for i in range(1, len(valid))
        if valid[i - 1][1] != valid[i][1]
    ]


def impulse_direction_from_values(md: list[float | None], signal: list[float | None],
                                  reference_price: float) -> str | None:
    """Return the latest valid MD/Signal position; no crossover is required.

    The reference_price argument is retained for call compatibility. MD==0
    and MD==Signal bars are skipped; the latest remaining position determines
    BUY (MD>Signal) or SELL (MD<Signal), even if prior bars had the same side.
    """
    valid = impulse_macd_valid_positions(md, signal)
    return valid[-1][1] if valid else None


def impulse_macd_direction(candles: list[Candle]) -> str | None:
    """Latest closed-candle LazyBear Impulse MACD line-position direction."""
    if len(candles) < IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 2:
        return None
    md, signal_line = impulse_macd_series(candles)
    return impulse_direction_from_values(md, signal_line, candles[-1].close)


def symbol_macd_confirmation_direction(macd_30m_direction: str | None) -> str | None:
    """Only the symbol's latest closed 30m Impulse MACD line position confirms its signal direction."""
    return macd_30m_direction if macd_30m_direction in ("BUY", "SELL") else None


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



def build_report(report_number: int, btc_symbol: str, btc_data: dict[str, Any],
                 signals: list[dict[str, Any]], btc_rsi: float | None,
                 btc_ratings: dict[str, str] | None = None) -> str:
    """Build the complete 7.97 text report. Telegram supports emphasis, not font colors."""
    digits = str(report_number).translate(str.maketrans("0123456789", "𝟬𝟭𝟮𝟯𝟰𝟱𝟲𝟳𝟴𝟵"))
    lines = [f"🔷 𝗥𝗘𝗣𝗢𝗥𝗧 #{digits} | Scanner 7.97 | Kraken Futures",
             "SQZMOM 5m → SQZMOM 15m → Symbol Impulse MACD 30m | ADX 5m/15m | RSI fatigue 1h"]
    btc_direction = btc_data.get("macd_30m_direction") or "N/A"
    btc_has_final_signal = any(item.get("symbol") == btc_symbol for item in signals)
    btc_status = "FINAL SIGNAL" if btc_has_final_signal else "NO CONFIRMED SIGNAL"
    lines.extend(["", "━━ BTC STATUS ━━",
                  f"BTC: {btc_symbol} | {btc_status} | SQZMOM 15m latest histogram color: {btc_data.get('sqz15_color','N/A')}",
                  f"BTC Impulse MACD 30m: {btc_direction}",
                  f"RSI 1h: {btc_rsi:.2f}" if btc_rsi is not None else "RSI 1h: N/A"])
    lines.append("BTC Technical Ratings (All) — 5m/15m/30m/1h/4h/1d: " + "/".join(
        str((btc_ratings or {}).get(tf) or "N/A")
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d")))
    if btc_rsi is not None and btc_rsi > 70:
        lines.append("🔴 𝗡𝗢 𝗕𝗨𝗬 — BTC RSI 1h is above 70 (informational warning)")
    elif btc_rsi is not None and btc_rsi < 30:
        lines.append("🔴 𝗡𝗢 𝗦𝗘𝗟𝗟 — BTC RSI 1h is below 30 (informational warning)")
    lines.append("BTC Impulse MACD (1d/4h/1h/30m/5m): " + "/".join(
        str(btc_data.get(f"macd_{tf}_direction", "N/A")) for tf in ("1d", "4h", "1h", "30m", "5m")))
    lines.extend(["", "━━ FINAL SIGNALS ━━"])
    if not signals:
        lines.append("No final BUY/SELL signals in this scan.")
    for item in signals:
        icon = "🟢" if item["direction"] == "BUY" else "🔴"
        lines.append(f"{icon} {item['symbol']} | {item['direction']} | "
                     f"ADX 5m/15m: {fmt_num(item.get('adx_5m'))}/{fmt_num(item.get('adx_15m'))} | "
                     f"Impulse MACD 30m: {item.get('macd_30m_direction','N/A')} | "
                     f"RSI 1h: {fmt_num(item.get('rsi_1h'))} | "
                     f"24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")
    lines.extend(["", "BTC charts are attached first; each final signal then has its own 30m chart + Impulse MACD."])
    return "\n".join(lines)


def fmt_num(value: Any) -> str:
    try:
        return f"{float(value):.2f}" if value is not None else "N/A"
    except (TypeError, ValueError):
        return "N/A"

def stale_data_report(stale_symbols: list[str]) -> str:
    shown = ", ".join(stale_symbols[:20])
    if len(stale_symbols) > 20:
        shown += f", and {len(stale_symbols) - 20} more"
    return (
        "Scanner 7.97 | DATA DELAY - SIGNALS WITHHELD\n"
        "No BUY or SELL signals are being reported because the latest closed "
        "5-minute SQZMOM/ADX, 15-minute ADX/exhaustion, or 30-minute Impulse MACD candle data is more than one full candle "
        "behind the latest expected closed candle.\n"
        f"Delayed symbols: {shown}\n"
        "Scanning will resume when candle data is current."
    )


# ---------------------------------------------------------------------------
# State and Telegram
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"schema_version":797, STATE_KEY:{
            "last_stale_fingerprint":None, "signal_cooldowns_until":{},
            "pending_sqzmom15":{}, "pending_rsi_fatigue":{},
            "pending_final_impulse5":{}, "last_initial_sqzmom5_candle":{}, "report_date_tehran":None,
            "report_counter_tehran":0}}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read state file {STATE_PATH}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    data = state.setdefault(STATE_KEY,{})
    defaults = {"last_stale_fingerprint":None,"signal_cooldowns_until":{},
        "pending_sqzmom15":{},"pending_rsi_fatigue":{},"pending_final_impulse5":{},"last_initial_sqzmom5_candle":{},
        "report_date_tehran":None,"report_counter_tehran":0}
    for key,value in defaults.items():
        data.setdefault(key,value)
    for key in ("signal_cooldowns_until","pending_sqzmom15","pending_rsi_fatigue","pending_final_impulse5","last_initial_sqzmom5_candle"):
        if not isinstance(data.get(key),dict):
            data[key]={}
    state["schema_version"] = 797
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

    reply_markup = {
        "inline_keyboard": [[
            {"text": "▶ START SCAN", "callback_data": "scanner797_start"},
            {"text": "■ STOP SCAN", "callback_data": "scanner797_stop"},
        ]]
    }
    try:
        for index, chunk in enumerate(chunks):
            payload = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            # Put one control keyboard under the final text chunk of every report.
            if index == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            response = SESSION.post(url, json=payload, timeout=25)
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



# ---------------------------------------------------------------------------
# Scanner 10.3 LuxAlgo SMC Order Block calculation (chart rendering only).
# These functions are intentionally isolated from every signal/pending filter.
# ---------------------------------------------------------------------------
SMC_INTERNAL_ENABLED = True
SMC_SWING_ENABLED = True
SMC_INTERNAL_LENGTH = 5
SMC_SWING_LENGTH = 50
SMC_OB_ATR_LENGTH = 200
SMC_OB_FILTER = "ATR"
SMC_OB_MITIGATION = "HIGHLOW"
SMC_OB_DISPLAY_COUNT = 5
SMC_COLORS = {
    ("internal", 1): "#3179F5", ("internal", -1): "#F77C80",
    ("swing", 1): "#1848CC", ("swing", -1): "#B22833",
}

@dataclass
class _SMCOrderBlock:
    # Keep LuxAlgo's raw parsedHighs/parsedLows ordering, including its
    # deliberate high-volatility swap, exactly as Scanner 10.3 does.
    bar_high: float
    bar_low: float
    bias: int
    source_index: int
    created_index: int


def _smc_true_ranges(candles: list[Candle]) -> list[float]:
    out = []
    for i, candle in enumerate(candles):
        out.append(candle.high-candle.low if i == 0 else max(
            candle.high-candle.low,
            abs(candle.high-candles[i-1].close),
            abs(candle.low-candles[i-1].close)))
    return out


def _smc_rma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    current = sum(values[:length]) / length
    out[length-1] = current
    for i in range(length, len(values)):
        current = (current*(length-1)+values[i])/length
        out[i] = current
    return out


def _smc_pine_leg_values(candles: list[Candle], length: int) -> list[int]:
    n=len(candles); legs=[0]*n; state=0
    highs=[x.high for x in candles]; lows=[x.low for x in candles]
    for i in range(n):
        if i >= length:
            pivot_i=i-length
            recent_high=max(highs[i-length+1:i+1])
            recent_low=min(lows[i-length+1:i+1])
            new_leg_high=highs[pivot_i]>recent_high
            new_leg_low=lows[pivot_i]<recent_low
            if new_leg_high: state=0
            elif new_leg_low: state=1
        legs[i]=state
    return legs


def _smc_pine_pivot_levels(candles: list[Candle], length: int):
    legs=_smc_pine_leg_values(candles,length)
    highs=[x.high for x in candles]; lows=[x.low for x in candles]
    out_high=[None]*len(candles); out_low=[None]*len(candles)
    pivot_high=None; pivot_low=None; previous_leg=legs[0] if legs else 0
    for i in range(1,len(candles)):
        if legs[i] != previous_leg:
            candidate=i-length
            if candidate>=0:
                if legs[i]==1: pivot_low=lows[candidate]
                else: pivot_high=highs[candidate]
        previous_leg=legs[i]
        out_high[i]=pivot_high; out_low[i]=pivot_low
    if out_high:
        out_high[0]=None; out_low[0]=None
    return out_high,out_low


def _smc_build_order_blocks(candles: list[Candle], length=SMC_INTERNAL_LENGTH, kind="internal"):
    """Port Scanner 10.3 LuxAlgo structure gating, OB extraction and mitigation."""
    n=len(candles)
    if n < max(SMC_OB_ATR_LENGTH,length)+2:
        return []
    atr=_smc_rma(_smc_true_ranges(candles),SMC_OB_ATR_LENGTH)
    parsed_high=[]; parsed_low=[]
    for i,bar in enumerate(candles):
        high_volatility=atr[i] is not None and (bar.high-bar.low)>=2.0*atr[i]
        parsed_high.append(bar.low if high_volatility else bar.high)
        parsed_low.append(bar.high if high_volatility else bar.low)
    legs=_smc_pine_leg_values(candles,length)
    if kind == "internal":
        swing_high_levels,swing_low_levels=_smc_pine_pivot_levels(candles,SMC_SWING_LENGTH)
    else:
        swing_high_levels=swing_low_levels=None
    pivot_high=None; pivot_low=None
    pivot_high_index=-1; pivot_low_index=-1
    pivot_high_crossed=False; pivot_low_crossed=False
    active=[]; previous_leg=legs[0]
    for i in range(1,n):
        if legs[i] != previous_leg:
            candidate=i-length
            if candidate>=0:
                if legs[i]==1:
                    pivot_low=candles[candidate].low
                    pivot_low_index=candidate
                    pivot_low_crossed=False
                else:
                    pivot_high=candles[candidate].high
                    pivot_high_index=candidate
                    pivot_high_crossed=False
        previous_leg=legs[i]
        high_extra=(kind != "internal" or
                    (pivot_high is not None and swing_high_levels[i] is not None
                     and pivot_high != swing_high_levels[i]))
        low_extra=(kind != "internal" or
                   (pivot_low is not None and swing_low_levels[i] is not None
                    and pivot_low != swing_low_levels[i]))
        if (high_extra and pivot_high is not None and not pivot_high_crossed
                and candles[i-1].close<=pivot_high and candles[i].close>pivot_high):
            pivot_high_crossed=True
            if i>pivot_high_index:
                idx=min(range(max(0,pivot_high_index),i),key=lambda k:parsed_low[k])
                active.insert(0,_SMCOrderBlock(parsed_high[idx],parsed_low[idx],1,idx,i))
                if len(active)>100: active.pop()
        if (low_extra and pivot_low is not None and not pivot_low_crossed
                and candles[i-1].close>=pivot_low and candles[i].close<pivot_low):
            pivot_low_crossed=True
            if i>pivot_low_index:
                idx=max(range(max(0,pivot_low_index),i),key=lambda k:parsed_high[k])
                active.insert(0,_SMCOrderBlock(parsed_high[idx],parsed_low[idx],-1,idx,i))
                if len(active)>100: active.pop()
        survivors=[]
        for ob in active:
            invalid=(ob.bias==-1 and candles[i].high>ob.bar_high) or (ob.bias==1 and candles[i].low<ob.bar_low)
            if not invalid: survivors.append(ob)
        active=survivors
    return [(kind,ob) for ob in active[:SMC_OB_DISPLAY_COUNT]]


def _smc_build_all_boxes(candles: list[Candle]):
    boxes=[]
    if SMC_INTERNAL_ENABLED:
        boxes.extend(_smc_build_order_blocks(candles,SMC_INTERNAL_LENGTH,"internal"))
    if SMC_SWING_ENABLED:
        boxes.extend(_smc_build_order_blocks(candles,SMC_SWING_LENGTH,"swing"))
    return boxes


def _smc_price_bounds(ob: _SMCOrderBlock):
    return min(ob.bar_high,ob.bar_low),max(ob.bar_high,ob.bar_low)


def _smc_visible_boxes(boxes, candles: list[Candle], visible_bars=50):
    if not candles: return []
    view=candles[-visible_bars:]
    lows=[bar.low for bar in view]; highs=[bar.high for bar in view]
    span=max(max(highs)-min(lows),max(highs)*0.001)
    y_min=min(lows)-span*0.08; y_max=max(highs)+span*0.08
    visible=[]
    for kind,ob in boxes:
        lo,hi=_smc_price_bounds(ob)
        if math.isfinite(lo) and math.isfinite(hi) and hi>y_min and lo<y_max:
            visible.append((kind,ob))
    return visible


def _draw_smc_boxes_10_3(ax, candles_all: list[Candle], visible_start: int, visible_bars=50):
    """Draw exact active Internal/Swing OB boxes from Scanner 10.3 on the price axis."""
    from matplotlib.patches import Rectangle
    boxes=_smc_build_all_boxes(candles_all)
    visible=_smc_visible_boxes(boxes,candles_all,visible_bars)
    for kind,ob in visible:
        lo,hi=_smc_price_bounds(ob)
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi<=lo:
            continue
        left=max(0,min(visible_bars-1,ob.source_index-visible_start))
        color=SMC_COLORS.get((kind,ob.bias),"#9CA3AF")
        ax.add_patch(Rectangle((left-0.42,lo),visible_bars-0.16-(left-0.42),hi-lo,
                               facecolor=color,edgecolor=color,alpha=0.28,linewidth=1.15,zorder=1))
        label=f"{kind.upper()} {'BULLISH' if ob.bias==1 else 'BEARISH'}"
        ax.text(visible_bars-0.8,(lo+hi)/2,label,color=color,fontsize=7,ha="right",va="center",
                bbox={"facecolor":"#111827","edgecolor":"none","alpha":0.72,"pad":1.2},zorder=5)
    return len(visible)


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
    if len(macd_values) != 50 or len(macd_signal_values) != 50 or any(v is None for v in macd_values) or any(v is None for v in macd_signal_values):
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
    btc_box_count = _draw_smc_boxes_10_3(price_ax, candles_30m_all, len(candles_30m_all)-50, 50)
    price_ax.set_title(f"{btc_symbol} | 30-minute | Last 50 closed candles | LuxAlgo Internal + Swing OBs ({btc_box_count})", fontsize=13, weight="bold")
    price_ax.set_ylabel("Price (USD)")
    price_ax.grid(True, alpha=0.2)
    x30 = list(range(50))
    macd_ax.plot(x30, macd_values, color="#2962FF", linewidth=1.5, label="MD", zorder=2)
    macd_ax.plot(x30, macd_signal_values, color="#FF6D00", linewidth=1.5, label="Signal", zorder=2)
    _draw_impulse_neutral_zones(macd_ax, macd_values, macd_signal_values)
    btc_offset = len(candles_30m_all) - 50
    btc_markers = [
        (index - btc_offset, direction)
        for index, direction in impulse_macd_transition_markers(macd_all, macd_signal_all)
        if btc_offset <= index < btc_offset + 50
    ]
    for marker_direction, marker, marker_color in (
        ("BUY", "^", "#00C853"), ("SELL", "v", "#D50000")
    ):
        selected = [(index, macd_values[index]) for index, direction in btc_markers
                    if direction == marker_direction]
        if selected:
            macd_ax.scatter(
                [item[0] for item in selected], [item[1] for item in selected],
                marker=marker, color=marker_color, s=75, zorder=5,
                label=f"{marker_direction} direction change",
            )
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


def create_symbol_30m_chart(symbol: str, output_dir: str, filename: str) -> str:
    """Create the required 50-closed-candle 30m price + Impulse MACD chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candles_all = fetch_candles(symbol, "30m", MACD_INTERVAL_MS)
    warmup = IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 20
    if len(candles_all) < max(50, warmup):
        raise RuntimeError(f"Insufficient 30m history for {symbol}: {len(candles_all)} candles")
    md_all, sig_all = impulse_macd_series(candles_all)
    candles = candles_all[-50:]
    md = md_all[-50:]
    sig = sig_all[-50:]
    if len(candles) != 50 or any(v is None for v in md) or any(v is None for v in sig):
        raise RuntimeError(f"Could not calculate 50 complete Impulse MACD points for {symbol}")
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22})
    fig, (price_ax, macd_ax) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.25]}, constrained_layout=True)
    _draw_candles(price_ax, candles)
    box_count = _draw_smc_boxes_10_3(price_ax, candles_all, len(candles_all)-50, 50)
    price_ax.set_title(f"{symbol} | 30-minute | Last 50 closed candles | LuxAlgo Internal + Swing OBs ({box_count})", fontsize=13, weight="bold")
    price_ax.set_ylabel("Price")
    price_ax.grid(True, alpha=0.2)
    x = list(range(50))
    macd_ax.plot(x, md, color="#2962FF", linewidth=1.5, label="MD", zorder=2)
    macd_ax.plot(x, [float(v) for v in sig], color="#FF6D00", linewidth=1.5, label="Signal", zorder=2)
    _draw_impulse_neutral_zones(macd_ax, md, sig)
    chart_offset = len(candles_all) - 50
    chart_markers = [
        (index - chart_offset, direction)
        for index, direction in impulse_macd_transition_markers(md_all, sig_all)
        if chart_offset <= index < chart_offset + 50
    ]
    for marker_direction, marker, marker_color in (
        ("BUY", "^", "#00C853"), ("SELL", "v", "#D50000")
    ):
        selected = [(index, md[index]) for index, direction in chart_markers
                    if direction == marker_direction]
        if selected:
            macd_ax.scatter(
                [item[0] for item in selected], [item[1] for item in selected],
                marker=marker, color=marker_color, s=75, zorder=5,
                label=f"{marker_direction} direction change",
            )
    macd_ax.axhline(0, color="#888888", linewidth=0.8, alpha=0.8)
    macd_ax.set_ylabel("Impulse MD")
    macd_ax.legend(loc="upper left", ncol=2, frameon=False)
    _format_chart_time_axis(macd_ax, candles)
    path = str(Path(output_dir) / filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def send_telegram_report_with_images(message: str, image_items: list[tuple[str, str]]) -> bool:
    """Send report text, then photos in the exact requested order."""
    for path, _caption in image_items:
        fp = Path(path)
        if not fp.is_file() or fp.stat().st_size < 1000:
            LOG.error("Chart validation failed: %s", path)
            return False
        with fp.open("rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                LOG.error("Invalid PNG chart: %s", path)
                return False
    if not send_telegram(message):
        return False
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    for path, caption in image_items:
        delivered = False
        for attempt in range(2):
            try:
                with open(path, "rb") as handle:
                    response = SESSION.post(url, data={"chat_id": chat_id, "caption": caption[:1000]},
                        files={"photo": (Path(path).name, handle, "image/png")}, timeout=90)
                response.raise_for_status()
                if not response.json().get("ok"):
                    raise RuntimeError("Telegram sendPhoto returned ok=false")
                delivered = True
                break
            except Exception as exc:
                LOG.warning("Photo send failed (%s, attempt %d): %s", path, attempt + 1, exc)
                if attempt == 0:
                    time.sleep(2)
        if not delivered:
            return False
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



# ---------------------------------------------------------------------------
# Native Technical Ratings — calculated only from closed Kraken Futures candles.
# Formula/conditions are ported from TradingView TechnicalRating v3 (2024-11-29),
# © TradingView, MPL-2.0: https://www.mozilla.org/en-US/MPL/2.0/ .
# No TradingView API, ticker resolution, or symbol search is used.
# ---------------------------------------------------------------------------

def _wma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    denom = length * (length + 1) / 2
    for i in range(length - 1, len(values)):
        window = values[i-length+1:i+1]
        out[i] = sum(v * (j + 1) for j, v in enumerate(window)) / denom
    return out


def _rolling_mean_deviation(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = values[i-length+1:i+1]
        mean = sum(window) / length
        out[i] = sum(abs(v - mean) for v in window) / length
    return out


def _rolling_midpoint(candles: list[Candle], length: int) -> list[float | None]:
    highs = rolling_extreme([c.high for c in candles], length, True)
    lows = rolling_extreme([c.low for c in candles], length, False)
    return [((float(h) + float(l)) / 2.0) if h is not None and l is not None else None
            for h, l in zip(highs, lows)]


def _stoch_series(candles: list[Candle], length: int = 14) -> list[float | None]:
    out: list[float | None] = [None] * len(candles)
    for i in range(length - 1, len(candles)):
        highest = max(c.high for c in candles[i-length+1:i+1])
        lowest = min(c.low for c in candles[i-length+1:i+1])
        span = highest - lowest
        out[i] = None if span == 0 else 100.0 * (candles[i].close - lowest) / span
    return out


def _stoch_rsi_series(closes: list[float], rsi_length: int = 14,
                      stoch_length: int = 14) -> list[float | None]:
    rsis = rsi_values(closes, rsi_length)
    out: list[float | None] = [None] * len(closes)
    for i in range(len(closes)):
        if i < stoch_length - 1:
            continue
        window = rsis[i-stoch_length+1:i+1]
        if any(v is None for v in window):
            continue
        low, high = min(float(v) for v in window), max(float(v) for v in window)
        out[i] = None if high == low else 100.0 * (float(rsis[i]) - low) / (high - low)
    return out


def _dmi_series(candles: list[Candle], length: int = 14) -> tuple[list[float | None], list[float | None]]:
    n = len(candles)
    plus = [0.0] * n
    minus = [0.0] * n
    tr = [0.0] * n
    for i in range(1, n):
        up = candles[i].high - candles[i-1].high
        down = candles[i-1].low - candles[i].low
        plus[i] = up if up > down and up > 0 else 0.0
        minus[i] = down if down > up and down > 0 else 0.0
        tr[i] = max(candles[i].high-candles[i].low,
                    abs(candles[i].high-candles[i-1].close),
                    abs(candles[i].low-candles[i-1].close))
    psm: list[float | None] = [None] * n
    msm: list[float | None] = [None] * n
    tsm: list[float | None] = [None] * n
    if n > length:
        psm[length] = sum(plus[1:length+1])
        msm[length] = sum(minus[1:length+1])
        tsm[length] = sum(tr[1:length+1])
        for i in range(length+1, n):
            psm[i] = float(psm[i-1]) - float(psm[i-1])/length + plus[i]
            msm[i] = float(msm[i-1]) - float(msm[i-1])/length + minus[i]
            tsm[i] = float(tsm[i-1]) - float(tsm[i-1])/length + tr[i]
    pdi: list[float | None] = [None] * n
    mdi: list[float | None] = [None] * n
    for i in range(n):
        if tsm[i] is not None and float(tsm[i]) > 0:
            pdi[i] = 100.0 * float(psm[i]) / float(tsm[i])
            mdi[i] = 100.0 * float(msm[i]) / float(tsm[i])
    return pdi, mdi


def _rating_status(score: float | None) -> str:
    if score is None or not math.isfinite(score):
        return "N/A"
    return "BUY" if score > 0.1 else "SELL" if score < -0.1 else "NEUTRAL"


def calculate_technical_rating(candles: list[Candle]) -> str:
    """Return TradingView-style Overall Technical Rating from closed OHLCV bars."""
    if len(candles) < 260:
        return "N/A"
    close = [c.close for c in candles]
    high = [c.high for c in candles]
    low = [c.low for c in candles]
    volume = [max(0.0, c.volume) for c in candles]
    price = close[-1]
    ma_ratings: list[float] = []
    other_ratings: list[float] = []

    def add_rating(target: list[float], value: float | None) -> None:
        if value is not None and math.isfinite(float(value)):
            target.append(float(value))

    # 15 Moving Average ratings: SMA/EMA 10,20,30,50,100,200 + HMA9 + VWMA20 + Ichimoku.
    for length in (10, 20, 30, 50, 100, 200):
        series = sma(close, length)
        add_rating(ma_ratings, math.copysign(1.0, price-float(series[-1])) if series[-1] is not None and price != float(series[-1]) else 0.0 if series[-1] is not None else None)
    for length in (10, 20, 30, 50, 100, 200):
        series = ema(close, length)
        add_rating(ma_ratings, math.copysign(1.0, price-float(series[-1])) if series[-1] is not None and price != float(series[-1]) else 0.0 if series[-1] is not None else None)
    wma_half = _wma(close, 4)
    wma_full = _wma(close, 9)
    hma_source = [2.0*float(a)-float(b) if a is not None and b is not None else 0.0
                  for a,b in zip(wma_half,wma_full)]
    hma = _wma(hma_source, 3)
    add_rating(ma_ratings, math.copysign(1.0, price-float(hma[-1])) if hma[-1] is not None and price != float(hma[-1]) else 0.0 if hma[-1] is not None else None)
    vwma: list[float | None] = [None] * len(close)
    for i in range(19, len(close)):
        vol_sum = sum(volume[i-19:i+1])
        if vol_sum > 0:
            vwma[i] = sum(close[j]*volume[j] for j in range(i-19,i+1))/vol_sum
    add_rating(ma_ratings, math.copysign(1.0, price-float(vwma[-1])) if vwma[-1] is not None and price != float(vwma[-1]) else 0.0 if vwma[-1] is not None else None)

    conversion = _rolling_midpoint(candles, 9)
    base = _rolling_midpoint(candles, 26)
    span_b = _rolling_midpoint(candles, 52)
    span_a: list[float | None] = [None] * len(close)
    for i in range(len(close)):
        if conversion[i] is not None and base[i] is not None:
            span_a[i] = (float(conversion[i])+float(base[i]))/2.0
    cloud_index = len(close)-1-26
    if cloud_index >= 0 and all(x[cloud_index] is not None for x in (span_a,span_b)) and all(x[-1] is not None for x in (conversion,base)):
        lead1, lead2 = float(span_a[cloud_index]), float(span_b[cloud_index])
        con, bas = float(conversion[-1]), float(base[-1])
        bull = lead1 > lead2 and bas > lead1 and con > bas and price > con
        bear = lead1 < lead2 and bas < lead1 and con < bas and price < con
        add_rating(ma_ratings, 1.0 if bull else -1.0 if bear else 0.0)

    # 11 oscillator ratings, using TradingView TechnicalRating v3 conditions.
    rsi = rsi_values(close, 14)
    if len(rsi) > 1 and rsi[-1] is not None and rsi[-2] is not None:
        add_rating(other_ratings, 1.0 if rsi[-1] < 30 and rsi[-2] < rsi[-1] else -1.0 if rsi[-1] > 70 and rsi[-2] > rsi[-1] else 0.0)

    raw_stoch = _stoch_series(candles,14)
    k_stoch = sma(raw_stoch,3)
    d_stoch = sma([float(v) if v is not None else None for v in k_stoch],3)
    if k_stoch[-1] is not None and d_stoch[-1] is not None:
        add_rating(other_ratings, 1.0 if k_stoch[-1] < 20 and d_stoch[-1] < 20 and k_stoch[-1] > d_stoch[-1] else -1.0 if k_stoch[-1] > 80 and d_stoch[-1] > 80 and k_stoch[-1] < d_stoch[-1] else 0.0)

    typical = [(h+l+c)/3.0 for h,l,c in zip(high,low,close)]
    cci_sma = sma(typical,20)
    cci_dev = _rolling_mean_deviation(typical,20)
    cci = [((typical[i]-float(cci_sma[i]))/(0.015*float(cci_dev[i])))
           if cci_sma[i] is not None and cci_dev[i] is not None and cci_dev[i] > 0 else None
           for i in range(len(close))]
    if cci[-1] is not None and cci[-2] is not None:
        add_rating(other_ratings, 1.0 if cci[-1] < -100 and cci[-1] > cci[-2] else -1.0 if cci[-1] > 100 and cci[-1] < cci[-2] else 0.0)

    adx = adx_values(candles,14)
    pdi, mdi = _dmi_series(candles,14)
    if adx[-1] is not None and adx[-2] is not None and pdi[-1] is not None and mdi[-1] is not None:
        add_rating(other_ratings, 1.0 if adx[-1] > 20 and adx[-1] > adx[-2] and pdi[-1] > mdi[-1] else -1.0 if adx[-1] > 20 and adx[-1] > adx[-2] and pdi[-1] < mdi[-1] else 0.0)

    hl2 = [(h+l)/2.0 for h,l in zip(high,low)]
    ao_fast, ao_slow = sma(hl2,5), sma(hl2,34)
    ao = [float(a)-float(b) if a is not None and b is not None else None for a,b in zip(ao_fast,ao_slow)]
    if len(ao)>=3 and all(v is not None for v in ao[-3:]):
        a0,a1,a2 = float(ao[-1]),float(ao[-2]),float(ao[-3])
        bull = (a1 <= 0 < a0) or (a0 > 0 and a1 > 0 and a0 > a1 and a2 > a1)
        bear = (a1 >= 0 > a0) or (a0 < 0 and a1 < 0 and a0 < a1 and a2 < a1)
        add_rating(other_ratings, 1.0 if bull else -1.0 if bear else 0.0)

    if len(close)>10:
        momentum_now, momentum_prev = close[-1]-close[-11], close[-2]-close[-12]
        add_rating(other_ratings, 1.0 if momentum_now > momentum_prev else -1.0 if momentum_now < momentum_prev else 0.0)

    macd_line = [float(a)-float(b) for a,b in zip(ema(close,12),ema(close,26))]
    macd_signal = ema(macd_line,9)
    if macd_signal[-1] is not None:
        add_rating(other_ratings, 1.0 if macd_line[-1] > macd_signal[-1] else -1.0 if macd_line[-1] < macd_signal[-1] else 0.0)

    stoch_rsi_raw = _stoch_rsi_series(close,14,14)
    k_srsi = sma(stoch_rsi_raw,3)
    d_srsi = sma([float(v) if v is not None else None for v in k_srsi],3)
    ema50 = ema(close,50)
    if k_srsi[-1] is not None and d_srsi[-1] is not None and ema50[-1] is not None:
        down_trend, up_trend = price < float(ema50[-1]), price > float(ema50[-1])
        add_rating(other_ratings, 1.0 if down_trend and k_srsi[-1] < 20 and d_srsi[-1] < 20 and k_srsi[-1] > d_srsi[-1] else -1.0 if up_trend and k_srsi[-1] > 80 and d_srsi[-1] > 80 and k_srsi[-1] < d_srsi[-1] else 0.0)

    wr: list[float | None] = [None] * len(close)
    for i in range(13,len(close)):
        hh=max(high[i-13:i+1]); ll=min(low[i-13:i+1])
        wr[i] = None if hh == ll else -100.0*(hh-close[i])/(hh-ll)
    if wr[-1] is not None and wr[-2] is not None:
        add_rating(other_ratings, 1.0 if wr[-1] < -80 and wr[-1] > wr[-2] else -1.0 if wr[-1] > -20 and wr[-1] < wr[-2] else 0.0)

    ema13 = ema(close,13)
    if ema13[-1] is not None and ema13[-2] is not None and ema50[-1] is not None:
        bull_power, bear_power = high[-1]-float(ema13[-1]), low[-1]-float(ema13[-1])
        bull_prev, bear_prev = high[-2]-float(ema13[-2]), low[-2]-float(ema13[-2])
        up_trend, down_trend = price > float(ema50[-1]), price < float(ema50[-1])
        add_rating(other_ratings, 1.0 if up_trend and bear_power < 0 and bear_power > bear_prev else -1.0 if down_trend and bull_power > 0 and bull_power < bull_prev else 0.0)

    bp: list[float] = []
    tr: list[float] = []
    for i,candle in enumerate(candles):
        prev_close = candles[i-1].close if i else candle.close
        bp.append(candle.close-min(candle.low,prev_close))
        tr.append(max(candle.high,candles[i-1].close if i else candle.close)-min(candle.low,candles[i-1].close if i else candle.close))
    uo = None
    if len(close)>=28:
        def ratio(length: int) -> float | None:
            den=sum(tr[-length:])
            return None if den == 0 else sum(bp[-length:])/den
        r7, r14, r28 = ratio(7), ratio(14), ratio(28)
        if r7 is not None and r14 is not None and r28 is not None:
            uo = 100.0*(4.0*r7+2.0*r14+r28)/7.0
    if uo is not None:
        add_rating(other_ratings, 1.0 if uo > 70 else -1.0 if uo < 30 else 0.0)

    ma_score = sum(ma_ratings)/len(ma_ratings) if ma_ratings else None
    other_score = sum(other_ratings)/len(other_ratings) if other_ratings else None
    if ma_score is None and other_score is None:
        return "N/A"
    total_score = ((ma_score or 0.0)+(other_score or 0.0))/2.0 if ma_score is not None and other_score is not None else (ma_score if ma_score is not None else other_score)
    return _rating_status(total_score)


def fetch_technical_ratings(symbols: list[str], bundles: dict[str, dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Calculate Overall Technical Ratings locally from each symbol's closed Kraken candles."""
    result: dict[str, dict[str, str]] = {}
    timeframe_keys = {"5m":"c5", "15m":"c15", "30m":"c30"}
    for raw_symbol in dict.fromkeys(str(s).upper() for s in symbols):
        bundle = bundles.get(raw_symbol, {})
        ratings: dict[str, str] = {}
        for timeframe, key in timeframe_keys.items():
            candles = bundle.get(key, [])
            try:
                ratings[timeframe] = calculate_technical_rating(candles) if len(candles) >= 260 else "N/A"
            except Exception as exc:
                ratings[timeframe] = "N/A"
                LOG.warning("Technical Ratings failed for %s %s; only this symbol/timeframe is skipped: %s",
                            raw_symbol, timeframe, exc)
        result[raw_symbol] = ratings
        if any(value == "N/A" for value in ratings.values()):
            LOG.warning("Native Technical Ratings incomplete for %s: %s", raw_symbol,
                        "/".join(ratings.get(tf,"N/A") for tf in ("5m","15m","30m")))
    return result


def fetch_btc_reporting_technical_ratings(
    btc_symbol: str,
    btc_bundle: dict[str, Any],
    existing_ratings: dict[str, str],
) -> dict[str, str]:
    """Add BTC-only 1h/4h/1d All Technical Ratings for display; never used as a signal gate."""
    ratings = dict(existing_ratings)
    timeframe_specs = (
        ("1h", btc_bundle.get("c1h"), INTERVAL_1H_MS),
        ("4h", None, 4 * 60 * 60 * 1000),
        ("1d", None, 24 * 60 * 60 * 1000),
    )
    for timeframe, candles, interval_ms in timeframe_specs:
        try:
            if candles is None:
                candles = fetch_candles(btc_symbol, timeframe, interval_ms)
                btc_bundle[f"c{timeframe}"] = candles
            if len(candles) < 260:
                ratings[timeframe] = "N/A"
                LOG.warning("BTC %s Technical Ratings unavailable: only %d closed candles",
                            timeframe, len(candles))
                continue
            if candle_is_stale(candles[-1], interval_ms):
                ratings[timeframe] = "N/A"
                LOG.warning("BTC %s Technical Ratings unavailable: latest closed candle is stale",
                            timeframe)
                continue
            ratings[timeframe] = calculate_technical_rating(candles)
        except Exception as exc:
            ratings[timeframe] = "N/A"
            LOG.warning("BTC %s Technical Ratings report value unavailable: %s", timeframe, exc)
    return ratings


def _ratings_conflict(direction: str, ratings: dict[str, str]) -> list[str]:
    """Strict alignment gate: all 5m/15m/30m ratings must equal the signal direction."""
    expected = str(direction).upper()
    return [tf for tf in ("5m", "15m", "30m")
            if str(ratings.get(tf, "N/A")).upper() != expected]


def _btc_ratings_consensus(ratings: dict[str, str]) -> str | None:
    """Return BUY/SELL only when BTC All ratings agree on 5m, 15m and 30m."""
    values = [str(ratings.get(tf, "N/A")).upper() for tf in ("5m", "15m", "30m")]
    if values[0] in ("BUY", "SELL") and values.count(values[0]) == 3:
        return values[0]
    return None


def fetch_symbol_bundle(symbol: str) -> tuple[str, dict[str, Any]]:
    """Fetch closed candles once per symbol for all independent 7.97 stages."""
    try:
        c5 = fetch_candles(symbol, "5m", SQZ_INTERVAL_MS)
        c15 = fetch_candles(symbol, "15m", INTERVAL_15M_MS)
        c30 = fetch_candles(symbol, "30m", MACD_INTERVAL_MS)
        c1h = fetch_candles(symbol, "1h", INTERVAL_1H_MS)
        if min(len(c5), len(c15), len(c30), len(c1h)) < 60:
            return symbol, {"reason": "insufficient_history"}
        for candles, interval, tf in ((c5,SQZ_INTERVAL_MS,"5m"),(c15,INTERVAL_15M_MS,"15m"),
                                      (c30,MACD_INTERVAL_MS,"30m"),(c1h,INTERVAL_1H_MS,"1h")):
            if candle_is_stale(candles[-1], interval):
                return symbol, {"reason":"stale_candles", "timeframe":tf}
        h1 = rsi_values([c.close for c in c1h], 14)
        rsi1h = float(h1[-1]) if h1 and h1[-1] is not None else None
        colors15 = histogram_colors(sqzmom_histogram(c15))
        impulse30 = impulse_macd_direction(c30)
        return symbol, {"reason":"ok", "c5":c5, "c15":c15, "c30":c30, "c1h":c1h,
                        "rsi_1h":rsi1h, "sqz5":detect_sqzmom_signal(c5),
                        "sqz15_color": colors15[-1] if colors15 else None,
                        "macd_30m_direction": impulse30,
                        "macd_5m_direction":impulse_macd_direction(c5) or "N/A"}
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason":"fetch_or_analysis_error", "error":str(exc)}


def _sqzmom_15m_confirms(color: str | None, direction: str) -> bool:
    if direction == "BUY":
        return color in ("LIGHT_GREEN", "DARK_RED")
    if direction == "SELL":
        return color in ("DARK_GREEN", "LIGHT_RED")
    return False


def _has_live_pending_direction(pending15: dict[str, Any], pending_rsi: dict[str, Any],
                                symbol: str, direction: str, now_ms: int) -> bool:
    """Prevent repeated same-direction 5m events from resetting a live wait timer."""
    for basket in (pending15, pending_rsi):
        entry = basket.get(symbol)
        if not isinstance(entry, dict) or entry.get("direction") != direction:
            continue
        try:
            if int(entry.get("expires_at", 0) or 0) > now_ms:
                return True
        except (TypeError, ValueError, OverflowError):
            continue
    return False


def _downstream_filters(bundle: dict[str, Any], direction: str) -> tuple[bool, dict[str, Any]]:
    """Re-run every post-5m filter; the initial 5m SQZMOM is deliberately excluded."""
    c5, c15, c30 = bundle["c5"], bundle["c15"], bundle["c30"]
    a5s, a15s = adx_values(c5), adx_values(c15)
    a5 = a5s[-1] if a5s else None
    a15 = a15s[-1] if a15s else None
    impulse = impulse_macd_direction(c30)
    adx_ok = a5 is not None and a15 is not None and a5 > ADX_MINIMUM and a15 > ADX_MINIMUM
    macd_ok = impulse == direction
    exhaustion = exhaustion_blocks_signal(c15, direction)
    ok = adx_ok and macd_ok and not exhaustion
    return ok, {"adx_5m":round(a5,4) if a5 is not None else None,
                "adx_15m":round(a15,4) if a15 is not None else None,
                "macd_30m_direction":impulse or "N/A", "exhaustion_blocked":exhaustion}


def _rsi_is_fatigued(rsi: float | None, direction: str) -> bool:
    return rsi is not None and ((direction == "BUY" and rsi > 70) or
                                (direction == "SELL" and rsi < 30))


def _next_report_number(scanner_state: dict[str, Any]) -> tuple[str, int]:
    today = datetime.now(REPORT_TIMEZONE).date().isoformat()
    if scanner_state.get("report_date_tehran") == today:
        return today, int(scanner_state.get("report_counter_tehran", 0)) + 1
    return today, 1


def _ordered_signals(items: list[dict[str, Any]], btc_direction: str | None) -> list[dict[str, Any]]:
    return sort_signals(items, btc_direction or "N/A")


def _weekly_change_pct(candles: list[Candle], current_price: Any) -> float | None:
    """Current price versus the close seven daily candles before the latest close."""
    if len(candles) < 8:
        return None
    recent = candles[-8:]
    if any(recent[i].time - recent[i - 1].time != 24 * 60 * 60 * 1000
           for i in range(1, len(recent))):
        return None
    try:
        price = float(current_price)
        reference = float(recent[0].close)
        if not math.isfinite(price) or not math.isfinite(reference) or price <= 0 or reference <= 0:
            return None
        return (price / reference - 1.0) * 100.0
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None


def _fetch_weekly_change(symbol: str, ticker: dict) -> tuple[str, float | None]:
    try:
        daily = fetch_candles(symbol, "1d", 24 * 60 * 60 * 1000)
        return symbol, _weekly_change_pct(daily, ticker.get("last") or ticker.get("markPrice"))
    except Exception as exc:
        LOG.warning("Weekly change unavailable for %s: %s", symbol, exc)
        return symbol, None


def build_weekly_mover_basket(instruments: list[dict], tickers: dict[str, dict],
                              btc_symbol: str) -> list[str]:
    """Choose up to five strongest positive and five strongest negative 7-day movers.

    One representative tradable contract is used per underlying currency pair;
    BTC is reserved for its existing informational/reporting role.
    """
    preferred: dict[str, tuple[tuple, str]] = {}
    prefix_rank = {"PF": 0, "PI": 1, "FF": 2, "FI": 3}
    for instrument in instruments:
        symbol = str(instrument.get("symbol", "")).upper()
        ticker = tickers.get(symbol)
        if not symbol or not ticker or symbol == btc_symbol:
            continue
        pair = str(ticker.get("pair") or instrument.get("pair") or "").upper()
        base = pair.split(":", 1)[0].split("/", 1)[0]
        if not pair or base in ("XBT", "BTC"):
            continue
        tag_rank = 0 if str(ticker.get("tag", "")).lower() == "perpetual" else 1
        prefix = symbol.split("_", 1)[0]
        try:
            maturity = int(instrument.get("maturityTime") or ticker.get("maturityTime") or 0)
        except (TypeError, ValueError, OverflowError):
            maturity = 0
        rank = (tag_rank, prefix_rank.get(prefix, 9), maturity if maturity > 0 else 0, symbol)
        current = preferred.get(pair)
        if current is None or rank < current[0]:
            preferred[pair] = (rank, symbol)

    candidates = sorted(value[1] for value in preferred.values())
    if not candidates:
        raise RuntimeError("No eligible non-BTC Kraken Futures contracts for weekly basket")

    changes: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(_fetch_weekly_change, symbol, tickers[symbol]): symbol
            for symbol in candidates
        }
        for future in as_completed(futures):
            symbol, change = future.result()
            if change is not None:
                changes[symbol] = change

    if not changes:
        raise RuntimeError("Could not calculate weekly changes for any Kraken Futures currency")

    positive = sorted(((s, v) for s, v in changes.items() if v > 0),
                      key=lambda item: item[1], reverse=True)[:5]
    negative = sorted(((s, v) for s, v in changes.items() if v < 0),
                      key=lambda item: item[1])[:5]
    if len(positive) != 5 or len(negative) != 5:
        raise RuntimeError(
            "Cannot form the required 5 positive + 5 negative weekly Kraken Futures basket "
            f"(available: positive={len(positive)}, negative={len(negative)}); "
            "full-market scanning is disabled"
        )
    selected = [symbol for symbol, _ in positive] + [symbol for symbol, _ in negative]
    LOG.info("Weekly mover basket: gainers=%s losers=%s",
             ",".join(f"{s}({v:+.2f}%)" for s, v in positive) or "none",
             ",".join(f"{s}({v:+.2f}%)" for s, v in negative) or "none")
    return selected


def run() -> int:
    state = load_state()
    scanner_state = state[STATE_KEY]
    now_ms = int(time.time() * 1000)
    cooldowns = _active_signal_cooldowns(scanner_state.get("signal_cooldowns_until", {}), now_ms)
    pending15 = scanner_state.setdefault("pending_sqzmom15", {})
    pending_rsi = scanner_state.setdefault("pending_rsi_fatigue", {})
    pending_final = scanner_state.setdefault("pending_final_impulse5", {})
    last_initial = scanner_state.setdefault("last_initial_sqzmom5_candle", {})

    instruments = get_instruments()
    tickers = get_tickers()
    btc_symbol = pick_btc_symbol(instruments)

    # Rebuild the 7-day mover basket at the beginning of every cycle.
    # Only BTC plus these ten (up to five per side when available) enter the
    # unchanged Scanner 7.97 signal pipeline; never fall back to the full market.
    weekly_movers = build_weekly_mover_basket(instruments, tickers, btc_symbol)
    signal_symbols = set(weekly_movers)
    symbols = sorted({btc_symbol, *weekly_movers})
    LOG.info("Cycle scan universe restricted to BTC + weekly movers: %s",
             ",".join(symbols))

    bundles: dict[str, dict[str, Any]] = {}
    errors = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_symbol_bundle, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            requested_symbol = futures[future]
            try:
                symbol, data = future.result()
            except Exception as exc:
                # A worker-level failure must never abort processing of the
                # remaining members of the BTC + weekly-mover scan universe.
                symbol = requested_symbol
                data = {"reason": "fetch_or_analysis_error", "error": str(exc)}
                LOG.warning("Market %s skipped after isolated worker failure: %s",
                            symbol, exc)
            bundles[symbol] = data
            if data.get("reason") == "fetch_or_analysis_error":
                errors += 1

    stale = [s for s,d in bundles.items() if d.get("reason") == "stale_candles"]
    if stale:
        LOG.warning("Skipping stale symbols individually: %s", ",".join(stale[:20]))

    # 1) A 5m SQZMOM event is admitted only once per newly closed 5m candle.
    for symbol, data in bundles.items():
        if symbol not in signal_symbols:
            continue
        if data.get("reason") != "ok":
            continue
        direction, pattern, last_color = data["sqz5"]
        candle_time = int(data["c5"][-1].time)
        previous_time = int(last_initial.get(symbol, 0) or 0)
        if direction in ("BUY", "SELL") and candle_time > previous_time:
            # Do not let a repeated same-direction 5m pattern reset an active
            # pending basket's original expiry. A genuinely opposite event may
            # supersede the older pending direction.
            live_same_direction = _has_live_pending_direction(
                pending15, pending_rsi, symbol, direction, now_ms
            )
            if not live_same_direction:
                pending_rsi.pop(symbol, None)
                pending15[symbol] = {"direction":direction, "created_at":now_ms,
                                     "expires_at":now_ms + PENDING_15M_MS,
                                     "initial_5m_candle_time":candle_time,
                                     "sqzmom5_pattern":pattern, "sqzmom5_color":last_color}
        last_initial[symbol] = candle_time

    final_candidates: dict[str, dict[str, Any]] = {}

    # 2) Pending 15m basket: only 15m SQZMOM color is rechecked for up to 30 minutes.
    for symbol, entry in list(pending15.items()):
        data = bundles.get(symbol)
        if now_ms >= int(entry.get("expires_at", 0)):
            pending15.pop(symbol, None)
            continue
        if symbol not in signal_symbols:
            continue
        if not data or data.get("reason") != "ok":
            continue
        direction = entry.get("direction")
        if not _sqzmom_15m_confirms(data.get("sqz15_color"), direction):
            continue
        pending15.pop(symbol, None)
        passed, metrics = _downstream_filters(data, direction)
        if not passed:
            continue
        if data.get("rsi_1h") is None or _rsi_is_fatigued(data.get("rsi_1h"), direction):
            pending_rsi[symbol] = {"direction":direction, "created_at":now_ms,
                                   "expires_at":now_ms + PENDING_RSI_MS,
                                   "initial_5m_candle_time":entry.get("initial_5m_candle_time")}
            continue
        final_candidates[symbol] = {"symbol":symbol, "direction":direction, **metrics,
            "rsi_1h":data.get("rsi_1h"), "change1h":change_1h(data["c15"]),
            "change24h":ticker_change_24h(tickers.get(symbol)), "candle_time":entry.get("initial_5m_candle_time")}

    # 3) Independent RSI-fatigue basket: max 60m; on release rerun all downstream filters,
    #    but never repeat the already-consumed 5m or 15m SQZMOM stages.
    for symbol, entry in list(pending_rsi.items()):
        data = bundles.get(symbol)
        if now_ms >= int(entry.get("expires_at", 0)):
            pending_rsi.pop(symbol, None)
            continue
        if symbol not in signal_symbols:
            continue
        if not data or data.get("reason") != "ok":
            continue
        direction = entry.get("direction")
        if data.get("rsi_1h") is None or _rsi_is_fatigued(data.get("rsi_1h"), direction):
            continue
        # All post-initial filters are rechecked after RSI returns to the allowed zone.
        if not _sqzmom_15m_confirms(data.get("sqz15_color"), direction):
            pending_rsi.pop(symbol, None)
            continue
        passed, metrics = _downstream_filters(data, direction)
        pending_rsi.pop(symbol, None)
        if not passed:
            continue
        final_candidates[symbol] = {"symbol":symbol, "direction":direction, **metrics,
            "rsi_1h":data.get("rsi_1h"), "change1h":change_1h(data["c15"]),
            "change24h":ticker_change_24h(tickers.get(symbol)), "candle_time":entry.get("initial_5m_candle_time")}

    # 4) Final independent basket: candidates that have passed every
    #    earlier stage wait up to 60m for BOTH closed 5m and 1m Impulse MACD
    #    directions to match. Earlier filters are not repeated during this wait.
    for symbol, candidate in final_candidates.items():
        existing = pending_final.get(symbol)
        if isinstance(existing, dict) and existing.get("direction") == candidate.get("direction"):
            # Preserve the original one-hour deadline; refresh display metadata only.
            existing["candidate"] = candidate
        else:
            pending_final[symbol] = {
                "direction": candidate["direction"],
                "created_at": now_ms,
                "expires_at": now_ms + PENDING_FINAL_IMPULSE_MS,
                "ready": False,
                "candidate": candidate,
            }

    final_candidates = {}
    for symbol, entry in list(pending_final.items()):
        if not isinstance(entry, dict):
            pending_final.pop(symbol, None)
            continue
        try:
            expires_at = int(entry.get("expires_at", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            pending_final.pop(symbol, None)
            continue
        if now_ms >= expires_at:
            pending_final.pop(symbol, None)
            LOG.info("Final 5m+1m Impulse wait expired: %s %s", symbol, entry.get("direction"))
            continue
        if symbol not in signal_symbols:
            continue

        direction = entry.get("direction")
        if direction not in ("BUY", "SELL"):
            pending_final.pop(symbol, None)
            continue

        # Revalidate both latest CLOSED timeframe directions on every scan,
        # including delivery retries. Neither confirmation remains valid if
        # either timeframe turns against the pending signal.
        data = bundles.get(symbol)
        if not data or data.get("reason") != "ok":
            entry["ready"] = False
            entry.pop("confirmed_at", None)
            continue

        try:
            candles_1m = fetch_candles(symbol, "1m", INTERVAL_1M_MS)
            if (len(candles_1m) < IMPULSE_LENGTH + IMPULSE_SIGNAL_LENGTH + 2
                    or candle_is_stale(candles_1m[-1], INTERVAL_1M_MS)):
                entry["ready"] = False
                entry.pop("confirmed_at", None)
                LOG.info("Final 1m Impulse data unavailable/stale: %s; keep waiting", symbol)
                continue
            impulse_1m_direction = impulse_macd_direction(candles_1m)
        except Exception as exc:
            entry["ready"] = False
            entry.pop("confirmed_at", None)
            LOG.warning("Final 1m Impulse check failed for %s; keep waiting: %s", symbol, exc)
            continue

        impulse_5m_direction = data.get("macd_5m_direction")
        if impulse_5m_direction != direction or impulse_1m_direction != direction:
            entry["ready"] = False
            entry.pop("confirmed_at", None)
            LOG.info("Final Impulse not aligned yet: %s signal=%s 5m=%s 1m=%s",
                     symbol, direction, impulse_5m_direction or "N/A",
                     impulse_1m_direction or "N/A")
            continue

        entry["ready"] = True
        entry["confirmed_at"] = now_ms
        LOG.info("Final 5m+1m Impulse confirmed: %s %s", symbol, direction)

        candidate = entry.get("candidate")
        if isinstance(candidate, dict):
            final_candidates[symbol] = candidate

    # 5) Final gate: each signal symbol's own All Technical Ratings must
    #    match the signal on all three closed timeframes. BTC ratings are report-only.
    final_signals = _filter_signals_by_cooldown(list(final_candidates.values()), cooldowns)
    rating_symbols = [btc_symbol] + [item["symbol"] for item in final_signals]
    ratings = fetch_technical_ratings(rating_symbols, bundles=bundles)
    aligned_signals: list[dict[str, Any]] = []
    for item in final_signals:
        symbol = str(item["symbol"]).upper()
        direction = str(item["direction"]).upper()
        symbol_ratings = ratings.get(symbol, {})
        symbol_conflicts = _ratings_conflict(direction, symbol_ratings)
        if symbol_conflicts:
            LOG.info(
                "Signal rejected by symbol Technical Ratings alignment: %s %s; "
                "symbol conflicts=%s symbol ratings=%s",
                symbol, direction, symbol_conflicts,
                "/".join(str(symbol_ratings.get(tf, "N/A")) for tf in ("5m", "15m", "30m")),
            )
            pending_final.pop(symbol, None)
            continue
        aligned_signals.append(item)
    final_signals = aligned_signals

    if not final_signals:
        LOG.info("No final signals after Technical Ratings direction filter; Telegram report suppressed. pending15=%d pending_rsi=%d pending_impulse5=%d errors=%d",
                 len(pending15), len(pending_rsi), len(pending_final), errors)
        scanner_state["signal_cooldowns_until"] = cooldowns
        scanner_state["pending_sqzmom15"] = pending15
        scanner_state["pending_rsi_fatigue"] = pending_rsi
        scanner_state["pending_final_impulse5"] = pending_final
        scanner_state["last_initial_sqzmom5_candle"] = last_initial
        save_state(state)
        return 0
    btc_data = bundles.get(btc_symbol)
    if not btc_data or btc_data.get("reason") != "ok":
        LOG.warning("BTC data unavailable: continuing all symbol signal processing without BTC priority")
        btc_data = {"reason":"unavailable", "macd_30m_direction":None,
                    "macd_5m_direction":"N/A", "rsi_1h":None,
                    "sqz15_color":"N/A"}
    btc_macd_direction = btc_data.get("macd_30m_direction")
    ordered = _ordered_signals(final_signals, btc_macd_direction)
    if not ordered:
        LOG.info("No final signals; Telegram report suppressed. pending15=%d pending_rsi=%d pending_impulse5=%d errors=%d",
                 len(pending15), len(pending_rsi), len(pending_final), errors)
        scanner_state["signal_cooldowns_until"] = cooldowns
        scanner_state["pending_sqzmom15"] = pending15
        scanner_state["pending_rsi_fatigue"] = pending_rsi
        scanner_state["pending_final_impulse5"] = pending_final
        scanner_state["last_initial_sqzmom5_candle"] = last_initial
        save_state(state)
        return 0
    # Higher-timeframe BTC Technical Ratings are report-only; the existing
    # 5m/15m/30m signal gate remains unchanged.
    btc_report_ratings = fetch_btc_reporting_technical_ratings(
        btc_symbol, btc_data, ratings.get(btc_symbol, {})
    )

    # BTC reporting-only higher timeframe MACD and RSI warning.
    btc_macd_by_tf = {"5m":btc_data.get("macd_5m_direction", "N/A"),
                      "30m":btc_macd_direction or "N/A"}
    if btc_data.get("reason") == "ok":
        for tf, interval in (("1h",INTERVAL_1H_MS),("4h",4*60*60*1000),("1d",24*60*60*1000)):
            try:
                c = btc_data.get("c1h") if tf == "1h" else btc_data.get(f"c{tf}")
                if c is None:
                    c = fetch_candles(btc_symbol, tf, interval)
                btc_macd_by_tf[tf] = impulse_macd_direction(c) or "N/A"
            except Exception as exc:
                LOG.warning("BTC %s MACD report value unavailable: %s", tf, exc)
                btc_macd_by_tf[tf] = "N/A"
    else:
        btc_macd_by_tf.update({"1h":"N/A", "4h":"N/A", "1d":"N/A"})
    btc_data.update({f"macd_{tf}_direction":value for tf,value in btc_macd_by_tf.items()})

    report_date, report_number = _next_report_number(scanner_state)
    message = build_report(report_number, btc_symbol, btc_data, ordered,
                           btc_data.get("rsi_1h"), btc_report_ratings)

    # BTC charts first when BTC data is available; then one chart per non-BTC signal.
    # BTC remains informational/priority-only and cannot prevent other symbols from being scanned.
    try:
        with tempfile.TemporaryDirectory(prefix="scanner797_charts_") as chart_dir:
            images: list[tuple[str,str]] = []
            # Both BTC status charts are mandatory. In particular, never send a
            # report that omits the always-required 50-candle BTC 30m + Impulse chart.
            # Send that required chart first, followed by the BTC 1h RSI chart.
            btc_pair = create_btc_chart_images(btc_symbol, chart_dir)
            images.extend([
                (btc_pair[0], "BTC | 30m | 50 closed candles + Impulse MACD"),
                (btc_pair[1], "BTC | 1h | 50 closed candles + RSI"),
            ])
            for item in ordered:
                if item["symbol"] == btc_symbol:
                    # The BTC status chart above also represents a BTC final signal.
                    continue
                try:
                    path = create_symbol_30m_chart(item["symbol"], chart_dir,
                        f"{item['symbol'].replace('/','_')}_30m_impulse_macd.png")
                    images.append((path, f"{item['symbol']} | 30m | 50 closed candles + Impulse MACD"))
                except Exception as exc:
                    # A failed chart for one signal must not suppress the report
                    # or the charts for other valid signals in this cycle.
                    LOG.warning("Signal chart skipped for %s; continuing report: %s",
                                item["symbol"], exc)
            delivered = send_telegram_report_with_images(message, images)
    except Exception as exc:
        LOG.exception("Scanner 7.97 report/chart pipeline failed: %s", exc)
        delivered = False

    if delivered:
        sent_at_ms = int(time.time() * 1000)
        for item in ordered:
            symbol = str(item["symbol"]).upper()
            cooldowns[symbol] = sent_at_ms + SIGNAL_COOLDOWN_MS
            pending_final.pop(symbol, None)
        scanner_state["report_date_tehran"] = report_date
        scanner_state["report_counter_tehran"] = report_number
        LOG.info("REPORT_SENT number=%s date_tehran=%s signals=%d pending15=%d pending_rsi=%d errors=%d",
                 report_number, report_date, len(ordered), len(pending15), len(pending_rsi), errors)
    else:
        LOG.warning("Report delivery incomplete; report counter and new cooldowns were not advanced")

    scanner_state["signal_cooldowns_until"] = cooldowns
    scanner_state["pending_sqzmom15"] = pending15
    scanner_state["pending_rsi_fatigue"] = pending_rsi
    scanner_state["pending_final_impulse5"] = pending_final
    scanner_state["last_initial_sqzmom5_candle"] = last_initial
    save_state(state)
    return 0


# ---------------------------------------------------------------------------
# Small self-tests: run with `python scanner.py --self-test`.
# ---------------------------------------------------------------------------
def _self_test() -> None:
    assert _sqzmom_15m_confirms("LIGHT_GREEN", "BUY")
    assert _sqzmom_15m_confirms("DARK_RED", "BUY")
    assert not _sqzmom_15m_confirms("DARK_GREEN", "BUY")
    assert _sqzmom_15m_confirms("DARK_GREEN", "SELL")
    assert _sqzmom_15m_confirms("LIGHT_RED", "SELL")
    assert not _sqzmom_15m_confirms("LIGHT_GREEN", "SELL")
    # Impulse confirmation is position-based; zero/equality bars are skipped, no crossover required.
    assert impulse_direction_from_values([2.0, 2.2, -2.4], [1.0, 1.1, -1.2], 100.0) == "SELL"
    assert impulse_direction_from_values([-2.0, -2.2, 2.4], [-1.0, -1.1, 1.2], 100.0) == "BUY"
    assert impulse_direction_from_values([2.0, 2.2, 2.4], [1.0, 1.1, 1.2], 100.0) == "BUY"
    assert impulse_direction_from_values([1.0, 0.0, 2.0, 3.0], [0.5, 0.1, 2.0, 4.0], 100.0) == "SELL"
    assert impulse_direction_from_values([1.0, 0.0, 2.0], [0.5, 0.1, 1.0], 100.0) == "BUY"
    assert impulse_direction_from_values([1.0, 1.1, 1.2], [1.0, 1.1, 1.2], 100.0) is None
    assert impulse_direction_from_values([1.0, 1.1, 1.2], [0.0, 0.4, 0.0], 100.0) == "BUY"
    assert impulse_macd_transition_markers(
        [1.0, 0.0, 2.0, -2.0, -3.0, 4.0],
        [0.5, 0.1, 2.0, -1.0, -2.0, 3.0],
    ) == [(3, "SELL"), (5, "BUY")]
    # LazyBear ZLEMA is EMA(src) + (EMA(src) - EMA(EMA(src))).
    zsource = [1.0, 2.0, 3.0, 4.0, 5.0]
    e1 = ema(zsource, 4)
    e2 = ema([float(value) for value in e1], 4)
    assert zlema(zsource, 4) == [2.0 * float(a) - float(b) for a, b in zip(e1, e2)]
    synthetic = [Candle(i * 1_800_000, 100+i, 102+i, 99+i, 101+i) for i in range(120)]
    md_series, signal_series = impulse_macd_series(synthetic)
    assert len(md_series) == len(synthetic) and len(signal_series) == len(synthetic)
    # LazyBear SMMA(34) warm-up is unavailable, not falsely painted as MD=0.
    assert all(value is None for value in md_series[:IMPULSE_LENGTH-1])
    assert md_series[IMPULSE_LENGTH-1] is not None
    # SMA(MD, 9) becomes valid only after nine real MD values (bars 34..42).
    assert all(value is None for value in signal_series[:IMPULSE_LENGTH+IMPULSE_SIGNAL_LENGTH-2])
    assert signal_series[IMPULSE_LENGTH+IMPULSE_SIGNAL_LENGTH-2] is not None
    assert signal_series[-1] is not None and math.isfinite(float(signal_series[-1]))
    assert _rsi_is_fatigued(70.01, "BUY")
    assert not _rsi_is_fatigued(70.0, "BUY")
    assert _rsi_is_fatigued(29.99, "SELL")
    assert not _rsi_is_fatigued(30.0, "SELL")
    assert _ratings_conflict("BUY", {"5m":"BUY", "15m":"BUY", "30m":"BUY"}) == []
    assert _ratings_conflict("BUY", {"5m":"BUY", "15m":"NEUTRAL", "30m":"BUY"}) == ["15m"]
    assert _ratings_conflict("SELL", {"5m":"SELL", "15m":"SELL", "30m":"BUY"}) == ["30m"]
    assert _ratings_conflict("BUY", {"5m":"BUY", "15m":"BUY", "30m":"N/A"}) == ["30m"]
    assert _btc_ratings_consensus({"5m":"BUY","15m":"BUY","30m":"BUY"}) == "BUY"
    assert _btc_ratings_consensus({"5m":"SELL","15m":"SELL","30m":"SELL"}) == "SELL"
    assert _btc_ratings_consensus({"5m":"BUY","15m":"SELL","30m":"BUY"}) is None
    assert _btc_ratings_consensus({"5m":"BUY","15m":"BUY","30m":"NEUTRAL"}) is None
    assert _btc_ratings_consensus({"5m":"N/A","15m":"N/A","30m":"N/A"}) is None
    test_rating_candles = [Candle(i*300000,100+i*0.1,102+i*0.1,99+i*0.1,101+i*0.1,10) for i in range(320)]
    assert calculate_technical_rating(test_rating_candles) in ("BUY","SELL","NEUTRAL")
    assert _rating_status(0.5) == "BUY" and _rating_status(0.1) == "NEUTRAL"
    assert _rating_status(-0.5) == "SELL" and _rating_status(-0.1) == "NEUTRAL"
    test_now = 1_000_000
    active = _active_signal_cooldowns({"BTC":test_now+SIGNAL_COOLDOWN_MS,"OLD":test_now},test_now)
    assert list(active) == ["BTC"]
    assert _filter_signals_by_cooldown([{"symbol":"BTC"},{"symbol":"ETH"}],active) == [{"symbol":"ETH"}]
    ordered_test = _ordered_signals([
        {"symbol":"A","direction":"BUY","change24h":1.0},
        {"symbol":"B","direction":"SELL","change24h":-2.0},
    ], "SELL")
    assert ordered_test[0]["direction"] == "SELL"
    # 15m confirmation and RSI baskets have separate state namespaces and expiries.
    st = {"pending_sqzmom15":{"ETH":{"expires_at":test_now+PENDING_15M_MS}},
          "pending_rsi_fatigue":{"BTC":{"expires_at":test_now+PENDING_RSI_MS}}}
    assert st["pending_sqzmom15"]["ETH"]["expires_at"]-test_now == 30*60*1000
    assert st["pending_rsi_fatigue"]["BTC"]["expires_at"]-test_now == 60*60*1000
    st["pending_final_impulse5"] = {"ETH":{"direction":"BUY", "created_at":test_now,
        "expires_at":test_now+PENDING_FINAL_IMPULSE_MS, "ready":False}}
    assert st["pending_final_impulse5"]["ETH"]["expires_at"]-test_now == 60*60*1000
    assert impulse_direction_from_values([2.0,2.1,2.2],[1.0,1.1,1.2],100.0) == "BUY"
    assert impulse_direction_from_values([-2.0,-2.1,-2.2],[-1.0,-1.1,-1.2],100.0) == "SELL"
    assert impulse_macd_neutral_positions([0.0,2.0,3.0,0.0],[1.0,2.0,3.0,0.0]) == {
        "md_zero":[0,3], "md_equals_signal":[1,2,3]}
    assert impulse_direction_from_values([2.0,0.0,-2.0],[1.0,0.0,-1.0],100.0) == "SELL"
    assert impulse_macd_transition_markers([2.0,0.0,-2.0],[1.0,0.0,-1.0]) == [(2,"SELL")]
    # A same-direction live pending entry must retain its original expiry.
    assert _has_live_pending_direction(
        {"ETH":{"direction":"BUY","expires_at":test_now+PENDING_15M_MS}},
        {}, "ETH", "BUY", test_now)
    assert not _has_live_pending_direction(
        {"ETH":{"direction":"BUY","expires_at":test_now+PENDING_15M_MS}},
        {}, "ETH", "SELL", test_now)
    assert not _has_live_pending_direction(
        {"ETH":{"direction":"BUY","expires_at":test_now}},
        {}, "ETH", "BUY", test_now)
    today, number = _next_report_number({"report_date_tehran":"2000-01-01","report_counter_tehran":99})
    assert number == 1 and len(today) == 10
    report = build_report(12,"PF_XBTUSD",{"macd_30m_direction":"BUY","rsi_1h":75,
        "macd_1d_direction":"BUY","macd_4h_direction":"BUY","macd_1h_direction":"BUY",
        "macd_5m_direction":"BUY", "sqz15_color":"DARK_RED"},[],75,
        {"5m":"BUY","15m":"BUY","30m":"BUY","1h":"BUY","4h":"BUY","1d":"BUY"})
    assert "Scanner 7.97" in report and "𝗡𝗢 𝗕𝗨𝗬" in report and "No final BUY/SELL signals" in report
    assert "30m/15m/5m" not in report and "Impulse MACD (1d/4h/1h/30m/5m)" in report
    assert "Technical Ratings (All) — 5m/15m/30m/1h/4h/1d: BUY/BUY/BUY/BUY/BUY/BUY" in report
    print("Scanner 7.97 self-tests: OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        try:
            sys.exit(run())
        except Exception:
            LOG.exception("Scanner 7.97 failed")
            sys.exit(1)
