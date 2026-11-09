#!/usr/bin/env python3
"""Scanner 7 - Kraken Futures, 15m SQZMOM + latest ChartPrime FVG.

Rebuilt from scratch around the user's final Scanner 7 specification.
Only CLOSED 15-minute candles are used. Every futures instrument is evaluated
independently; BTC is displayed first but never filters other symbols.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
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
TIMEFRAME = "15m"
INTERVAL_MS = 15 * 60 * 1000
CANDLE_LIMIT = 500
MAX_CANDLE_AGE_MS = INTERVAL_MS
WORKERS = max(2, min(20, int(os.getenv("SCAN_WORKERS", "10"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
# New key intentionally isolates this rebuilt scanner from old Scanner 7 state.
STATE_KEY = "scanner7_rebuilt_sqzmom_fvg_v1"

# LazyBear SQZMOM source inputs. Histogram val uses KC length 20; the other
# inputs are retained here to document the exact source defaults.
BB_LENGTH = 20
BB_MULT = 2.0
KC_LENGTH = 20
KC_MULT = 1.5
USE_TRUE_RANGE = True

# ChartPrime FVG Volume Profile defaults relevant to the MAIN FVG rectangle.
FVG_GAP_FILTER = 0.5
FVG_STDEV_LENGTH = 200
FVG_TOUCH_LOOKBACK = 4

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner7")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner7-SQZMOM-FVG/1.0", "Accept": "application/json"})


@dataclass(frozen=True)
class Candle:
    time: int  # open timestamp in milliseconds
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class FVG:
    direction: str  # BUY / SELL
    top: float
    bottom: float
    created_index: int
    active: bool = True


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


def fetch_candles(symbol: str) -> list[Candle]:
    url = f"{CHARTS_URL}/trade/{symbol}/{TIMEFRAME}"
    payload = request_json(url, params={"count": CANDLE_LIMIT})
    now_ms = int(time.time() * 1000)
    unique: dict[int, Candle] = {}
    for row in payload.get("candles", []):
        try:
            candle = Candle(
                time=_timestamp_ms(row["time"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row.get("volume", 0) or 0),
            )
            if not all(math.isfinite(v) for v in (candle.open, candle.high, candle.low, candle.close)):
                continue
            if candle.high < max(candle.open, candle.close, candle.low):
                continue
            if candle.low > min(candle.open, candle.close, candle.high):
                continue
            # A candle is included only after its full 15-minute interval ends.
            if candle.time + INTERVAL_MS <= now_ms:
                unique[candle.time] = candle
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return [unique[key] for key in sorted(unique)]


def candle_is_stale(candle: Candle, now_ms: int | None = None) -> bool:
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    closed_at = candle.time + INTERVAL_MS
    return closed_at > now_ms or now_ms - closed_at > MAX_CANDLE_AGE_MS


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


BUY_PATTERNS = {
    ("LIGHT_RED", "DARK_RED", "DARK_RED"),
    ("DARK_GREEN", "LIGHT_GREEN", "LIGHT_GREEN"),
}
SELL_PATTERNS = {
    ("LIGHT_GREEN", "DARK_GREEN", "DARK_GREEN"),
    ("DARK_RED", "LIGHT_RED", "LIGHT_RED"),
}


def detect_sqzmom_signal(candles: list[Candle]) -> tuple[str | None, list[str] | None, str | None]:
    histogram = sqzmom_histogram(candles)
    colors = histogram_colors(histogram)
    latest_color = colors[-1] if colors else None
    last_three = colors[-3:]
    if len(last_three) != 3 or any(color is None for color in last_three):
        return None, None, latest_color
    pattern = tuple(str(color) for color in last_three)
    if pattern in BUY_PATTERNS:
        return "BUY", list(pattern), latest_color
    if pattern in SELL_PATTERNS:
        return "SELL", list(pattern), latest_color
    return None, list(pattern), latest_color


# ---------------------------------------------------------------------------
# ChartPrime FVG Volume Profile: main FVG rectangles only
# ---------------------------------------------------------------------------
def rolling_population_stdev(values: list[float | None], length: int) -> list[float | None]:
    """Pine ta.stdev(series, length), whose default biased=true is population SD."""
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if any(value is None for value in window):
            continue
        nums = [float(value) for value in window]
        mean = sum(nums) / length
        variance = sum((value - mean) ** 2 for value in nums) / length
        out[i] = math.sqrt(max(0.0, variance))
    return out


def active_main_fvgs(candles: list[Candle]) -> list[FVG]:
    """Replay every main FVG rectangle and its individual ChartPrime lifecycle.

    All main bullish/bearish FVG boxes are retained independently until price
    invalidates each one. A later FVG does not replace or invalidate older
    still-active boxes. Volume-profile sub-rectangles are never included.
    """
    n = len(candles)
    if n < FVG_STDEV_LENGTH + 2:
        return []

    # Pine's normalized gap series, matching the ChartPrime source logic.
    bullish_gap_series: list[float | None] = [None] * n
    bearish_gap_series: list[float | None] = [None] * n
    for i in range(2, n):
        bullish_gap_series[i] = candles[i - 2].low - candles[i].high
        bearish_gap_series[i] = candles[i].low - candles[i - 2].high
    bullish_sd = rolling_population_stdev(bullish_gap_series, FVG_STDEV_LENGTH)
    bearish_sd = rolling_population_stdev(bearish_gap_series, FVG_STDEV_LENGTH)

    active: list[FVG] = []
    for i in range(2, n):
        current = candles[i]
        two_back = candles[i - 2]
        middle = candles[i - 1]

        # ChartPrime removes each box separately when price crosses its far edge.
        active = [zone for zone in active if not (
            (zone.direction == "BUY" and current.low < zone.bottom) or
            (zone.direction == "SELL" and current.high > zone.top)
        )]

        bull_den = bullish_sd[i]
        bear_den = bearish_sd[i]
        bull_gap = current.low - two_back.high
        bear_gap = two_back.low - current.high
        bull_normalized = bull_gap / bull_den if bull_den is not None and bull_den > 0 else None
        bear_normalized = bear_gap / bear_den if bear_den is not None and bear_den > 0 else None

        # Source conditions: low > high[2], high[1] > high[2], normalized gap > filter.
        if (bull_gap > 0 and middle.high > two_back.high
                and bull_normalized is not None and bull_normalized > FVG_GAP_FILTER):
            active.append(FVG("BUY", top=current.low, bottom=two_back.high,
                              created_index=i, active=True))
        # Source conditions: high < low[2], low[1] < low[2], normalized gap > filter.
        if (bear_gap > 0 and middle.low < two_back.low
                and bear_normalized is not None and bear_normalized > FVG_GAP_FILTER):
            active.append(FVG("SELL", top=two_back.low, bottom=current.high,
                              created_index=i, active=True))

    return active


def body_touches_fvg(candle: Candle, zone: FVG) -> bool:
    body_top = max(candle.open, candle.close)
    body_bottom = min(candle.open, candle.close)
    # Inclusive comparisons count an exact boundary touch as a touch.
    return body_top >= zone.bottom and body_bottom <= zone.top


def fvg_confirms(candles: list[Candle], direction: str,
                 zones: list[FVG] | None = None) -> bool:
    """Confirm a direction when a recent candle body touches ANY active main FVG.

    The last four closed candles are tested against every currently valid box
    of the requested direction. Boxes remain eligible until individually
    crossed/invalidated by price, regardless of when they were created.
    """
    if not zones:
        return False
    first_recent = max(0, len(candles) - FVG_TOUCH_LOOKBACK)
    eligible_zones = [z for z in zones if z.active and z.direction == direction]
    for zone in eligible_zones:
        # ChartPrime's main rectangle begins at bar_index - 1.
        first_eligible = max(first_recent, zone.created_index - 1)
        if any(body_touches_fvg(candles[i], zone)
               for i in range(first_eligible, len(candles))):
            return True
    return False


def analyze_candles(candles: list[Candle]) -> dict[str, Any]:
    if len(candles) < max(60, FVG_STDEV_LENGTH + 2):
        return {"reason": "insufficient_history", "candle_count": len(candles)}
    if candle_is_stale(candles[-1]):
        return {"reason": "stale_candles", "candle_time": candles[-1].time}

    sqz_direction, pattern, last_sqz_color = detect_sqzmom_signal(candles)
    zones = active_main_fvgs(candles)
    buy_boxes = sum(1 for z in zones if z.direction == "BUY")
    sell_boxes = sum(1 for z in zones if z.direction == "SELL")
    zone_status = f"BUY_ACTIVE:{buy_boxes}|SELL_ACTIVE:{sell_boxes}"

    confirmed_direction = None
    if sqz_direction and fvg_confirms(candles, sqz_direction, zones):
        confirmed_direction = sqz_direction

    return {
        "reason": "signal" if confirmed_direction else "no_signal",
        "direction": confirmed_direction,
        "sqzmom_direction": sqz_direction,
        "sqzmom_pattern": pattern,
        "last_sqzmom_color": last_sqz_color or "N/A",
        "active_fvgs": zone_status,
        "active_buy_fvg_count": buy_boxes,
        "active_sell_fvg_count": sell_boxes,
        "candle_time": candles[-1].time,
        "change1h": change_1h(candles),
    }


def analyze_market(symbol: str) -> tuple[str, dict[str, Any]]:
    try:
        candles = fetch_candles(symbol)
        return symbol, analyze_candles(candles)
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc)}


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
    if any(last_five[i].time - last_five[i - 1].time != INTERVAL_MS for i in range(1, 5)):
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
    return (f"{prefix}{icon} {item['symbol']} | {direction} | "
            f"24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")


def btc_status_line(symbol: str, data: dict[str, Any]) -> str:
    return (f"BTC: {symbol} | NO CONFIRMED SIGNAL | "
            f"SQZMOM last color: {data.get('last_sqzmom_color', 'N/A')} | "
            f"Active main FVG boxes: {data.get('active_fvgs', 'NONE')}")


def sort_signals(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def rank(item: dict[str, Any]) -> tuple[bool, float]:
        value = item.get("change24h")
        return (value is None, -(float(value) if value is not None else 0.0))
    buys = sorted((x for x in items if x["direction"] == "BUY"), key=rank)
    sells = sorted((x for x in items if x["direction"] == "SELL"), key=rank)
    return buys + sells


def build_report(btc_symbol: str, btc_data: dict[str, Any], btc_ticker: dict | None,
                 alt_items: list[dict[str, Any]]) -> str:
    lines = ["Scanner 7 | Kraken Futures | 15m | SQZMOM + Active Main FVGs"]
    if btc_data.get("direction") in ("BUY", "SELL"):
        btc_item = {
            "symbol": btc_symbol,
            "direction": btc_data["direction"],
            "change24h": ticker_change_24h(btc_ticker),
            "change1h": btc_data.get("change1h"),
        }
        lines.append(signal_line(btc_item, prefix="BTC: "))
    else:
        lines.append(btc_status_line(btc_symbol, btc_data))

    ordered = sort_signals(alt_items)
    if ordered:
        lines.extend(signal_line(item) for item in ordered)
    else:
        lines.append("No confirmed altcoin signals.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# State and Telegram
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"schema_version": 71, STATE_KEY: {"last_reported_candles": {}, "last_btc_report_candle": None}}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read state file {STATE_PATH}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    data = state.setdefault(STATE_KEY, {})
    data.setdefault("last_reported_candles", {})
    data.setdefault("last_btc_report_candle", None)
    state["schema_version"] = 71
    return state


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram secrets are not configured; report is printed to Actions log only")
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
        response = SESSION.post(url, json={
            "chat_id": chat_id,
            "text": chunk,
            "disable_web_page_preview": True,
        }, timeout=25)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {result}")


def run() -> int:
    state = load_state()
    scanner_state = state[STATE_KEY]
    last_reported: dict[str, int] = scanner_state["last_reported_candles"]

    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({str(item.get("symbol", "")).upper() for item in instruments if item.get("symbol")})
    btc_symbol = pick_btc_symbol(instruments)

    # BTC is evaluated first for report ordering only. It is not a filter.
    btc_name, btc_data = analyze_market(btc_symbol)
    if btc_name != btc_symbol:
        raise RuntimeError("BTC analysis returned an unexpected symbol")
    if btc_data.get("reason") in {"fetch_or_analysis_error", "insufficient_history", "stale_candles"}:
        raise RuntimeError(f"BTC data is not reliable: {btc_data}")

    btc_candle_time = int(btc_data["candle_time"])
    btc_new_candle = scanner_state.get("last_btc_report_candle") != btc_candle_time

    alt_symbols = [symbol for symbol in symbols if symbol != btc_symbol]
    new_alt_signals: list[dict[str, Any]] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(analyze_market, symbol): symbol for symbol in alt_symbols}
        for future in as_completed(futures):
            symbol, data = future.result()
            if data.get("reason") == "fetch_or_analysis_error":
                errors += 1
                continue
            if data.get("reason") != "signal":
                continue
            candle_time = int(data["candle_time"])
            if last_reported.get(symbol) == candle_time:
                continue
            new_alt_signals.append({
                "symbol": symbol,
                "direction": data["direction"],
                "change24h": ticker_change_24h(tickers.get(symbol)),
                "change1h": data.get("change1h"),
                "candle_time": candle_time,
            })
            last_reported[symbol] = candle_time

    # Report once per new BTC 15m close, or immediately if a newly confirmed
    # altcoin signal appears between BTC report cycles.
    should_report = btc_new_candle or bool(new_alt_signals)
    if should_report:
        message = build_report(btc_symbol, btc_data, tickers.get(btc_symbol), new_alt_signals)
        send_telegram(message)
        scanner_state["last_btc_report_candle"] = btc_candle_time
        LOG.info("REPORT_SENT btc_signal=%s new_alt_signals=%s errors=%s",
                 btc_data.get("direction"), len(new_alt_signals), errors)
    else:
        LOG.info("No new 15m report event; btc_status=%s alt_signals=%s errors=%s",
                 btc_data.get("direction") or "NONE", len(new_alt_signals), errors)

    scanner_state["last_reported_candles"] = last_reported
    save_state(state)
    return 0


# ---------------------------------------------------------------------------
# Small self-tests: run with `python scanner.py --self-test`.
# ---------------------------------------------------------------------------
def _self_test() -> None:
    # Verify all four exact color patterns map to the agreed directions.
    expected = {
        ("LIGHT_RED", "DARK_RED", "DARK_RED"): "BUY",
        ("DARK_GREEN", "LIGHT_GREEN", "LIGHT_GREEN"): "BUY",
        ("LIGHT_GREEN", "DARK_GREEN", "DARK_GREEN"): "SELL",
        ("DARK_RED", "LIGHT_RED", "LIGHT_RED"): "SELL",
    }
    for pattern, direction in expected.items():
        assert ("BUY" if pattern in BUY_PATTERNS else "SELL" if pattern in SELL_PATTERNS else None) == direction

    old_valid_box = FVG("BUY", top=105.0, bottom=100.0, created_index=0, active=True)
    newer_valid_box = FVG("BUY", top=95.0, bottom=90.0, created_index=1, active=True)
    recent_candles = [
        Candle(i * INTERVAL_MS, 99, 103, 98, 102) for i in range(4)
    ]
    assert body_touches_fvg(recent_candles[-1], old_valid_box)
    assert not body_touches_fvg(recent_candles[-1], newer_valid_box)
    # A valid older box remains eligible even when a newer box also exists.
    assert fvg_confirms(recent_candles, "BUY", [old_valid_box, newer_valid_box])
    assert not fvg_confirms(recent_candles, "SELL", [old_valid_box, newer_valid_box])
    invalidated_box = FVG("BUY", top=105.0, bottom=100.0, created_index=0, active=False)
    assert not fvg_confirms(recent_candles, "BUY", [invalidated_box])

    # A body touch is based on open/close, not wick-only overlap.
    wick_only = Candle(0, 108, 109, 103, 107)
    assert not body_touches_fvg(wick_only, old_valid_box)

    # Validate ordering: BUY group first; descending 24h change within each group.
    rows = [
        {"symbol": "S1", "direction": "SELL", "change24h": 8.0},
        {"symbol": "B1", "direction": "BUY", "change24h": 2.0},
        {"symbol": "B2", "direction": "BUY", "change24h": 9.0},
        {"symbol": "S2", "direction": "SELL", "change24h": -2.0},
    ]
    assert [x["symbol"] for x in sort_signals(rows)] == ["B2", "B1", "S1", "S2"]
    print("Scanner 7 self-tests: OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        try:
            sys.exit(run())
        except Exception:
            LOG.exception("Scanner 7 failed")
            sys.exit(1)
