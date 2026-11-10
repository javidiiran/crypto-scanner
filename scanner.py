#!/usr/bin/env python3
"""Scanner 8 — Kraken Futures | BTC-only LuxAlgo SMC Order Block scanner.

Runs on a five-minute schedule. Signal timeframe: 15 minutes. Only closed BTC
candles are used for SMC. Other Futures markets are ranked by 24h price change;
no indicator is applied to those markets.

The LuxAlgo source supplied by the user is licensed CC BY-NC-SA 4.0.
This implementation reconstructs only its Internal and Swing Order Block
logic; FVG, BOS/CHoCH display, and all other SMC features are intentionally
excluded from signal confirmation.
"""
from __future__ import annotations

import email.utils
import hashlib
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

BASE_URL = "https://futures.kraken.com"
CHARTS_URL = f"{BASE_URL}/api/charts/v1"
INSTRUMENTS_URL = f"{BASE_URL}/derivatives/api/v3/instruments"
TICKERS_URL = f"{BASE_URL}/derivatives/api/v3/tickers"
TIMEFRAME = "15m"
INTERVAL_MS = 15 * 60 * 1000
HOUR_MS = 60 * 60 * 1000
COOLDOWN_MS = 2 * HOUR_MS
SCAN_INTERVAL_MINUTES = 5
CANDLE_LIMIT = int(os.getenv("BTC_CANDLE_LIMIT", "5000"))
ATR_LENGTH = 200
INTERNAL_PIVOT_LENGTH = 5
SWING_PIVOT_LENGTH = 50
MAX_ORDER_BLOCKS_PER_TYPE = 100
TOP_N = 30
WORKERS = max(2, min(16, int(os.getenv("SCAN_WORKERS", "10"))))
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
STATE_KEY = "scanner8_luxalgo_smc_btc_ob_v1"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner8")
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner8-Kraken-Futures/1.0", "Accept": "application/json"})
SERVER_DATE_MS: int | None = None
SERVER_DATE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Candle:
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class OrderBlock:
    high: float
    low: float
    time: int
    direction: str  # BUY = bullish OB; SELL = bearish OB
    family: str     # INTERNAL or SWING
    created_at: int = 0  # candle time when the source script created this OB

    @property
    def key(self) -> str:
        raw = f"{self.family}|{self.direction}|{self.time}|{self.created_at}|{self.high:.16g}|{self.low:.16g}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    @property
    def lower(self) -> float:
        return min(self.high, self.low)

    @property
    def upper(self) -> float:
        return max(self.high, self.low)


def _timestamp_ms(value: Any) -> int:
    stamp = int(float(value))
    return stamp * 1000 if stamp < 100_000_000_000 else stamp


def request_json(url: str, params: dict | None = None, attempts: int = 4) -> Any:
    global SERVER_DATE_MS
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=30)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            date_header = response.headers.get("Date")
            if date_header:
                try:
                    dt = email.utils.parsedate_to_datetime(date_header)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    parsed = int(dt.timestamp() * 1000)
                    with SERVER_DATE_LOCK:
                        SERVER_DATE_MS = max(SERVER_DATE_MS or parsed, parsed)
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
    with SERVER_DATE_LOCK:
        value = SERVER_DATE_MS
    return value if value is not None else int(time.time() * 1000)


def get_instruments() -> list[dict[str, Any]]:
    payload = request_json(INSTRUMENTS_URL)
    accepted = {"futures_inverse", "futures_vanilla", "flexible_futures"}
    rows: list[dict[str, Any]] = []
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


def get_tickers() -> dict[str, dict[str, Any]]:
    payload = request_json(TICKERS_URL)
    return {str(row.get("symbol", "")).upper(): row
            for row in payload.get("tickers", []) if row.get("symbol")}


def pick_btc_symbol(instruments: list[dict[str, Any]]) -> str:
    symbols = {str(row.get("symbol", "")).upper() for row in instruments}
    for candidate in ("PF_XBTUSD", "PI_XBTUSD", "FI_XBTUSD", "FF_XBTUSD", "PF_BTCUSD", "PI_BTCUSD"):
        if candidate in symbols:
            return candidate
    matches = sorted(s for s in symbols if "XBT" in s or "BTC" in s)
    if not matches:
        raise RuntimeError("Could not identify a BTC Futures contract")
    return matches[0]


def fetch_candles(symbol: str, resolution: str = "15m", count: int = CANDLE_LIMIT) -> list[Candle]:
    url = f"{CHARTS_URL}/trade/{symbol}/{resolution}"
    payload = request_json(url, params={"count": count})
    interval = INTERVAL_MS if resolution == "15m" else HOUR_MS if resolution == "1h" else None
    if interval is None:
        raise ValueError(f"Unsupported resolution: {resolution}")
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
            if not all(math.isfinite(v) for v in vals) or candle.open <= 0 or candle.close <= 0:
                continue
            if candle.high < max(candle.open, candle.close, candle.low):
                continue
            if candle.low > min(candle.open, candle.close, candle.high):
                continue
            if candle.time + interval <= now_ms:
                unique[candle.time] = candle
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return [unique[k] for k in sorted(unique)]


def ticker_change_24h(ticker: dict[str, Any] | None) -> float | None:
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


def change_1h_from_15m(candles: list[Candle]) -> float | None:
    """BTC hourly move from the latest closed 15m close vs. four bars earlier."""
    if len(candles) < 5:
        return None
    window = candles[-5:]
    if any(window[i].time - window[i - 1].time != INTERVAL_MS for i in range(1, 5)):
        return None
    return (window[-1].close / window[0].close - 1.0) * 100.0 if window[0].close else None


def change_1h_from_hourly(candles: list[Candle]) -> float | None:
    """One-hour close-to-close return from two consecutive closed 1h candles."""
    if len(candles) < 2:
        return None
    previous, latest = candles[-2], candles[-1]
    if latest.time - previous.time != HOUR_MS or previous.close <= 0:
        return None
    return (latest.close / previous.close - 1.0) * 100.0


def true_ranges(candles: list[Candle]) -> list[float]:
    out: list[float] = []
    previous: float | None = None
    for candle in candles:
        tr = candle.high - candle.low if previous is None else max(
            candle.high - candle.low,
            abs(candle.high - previous), abs(candle.low - previous),
        )
        out.append(tr)
        previous = candle.close
    return out


def rma(values: list[float], length: int) -> list[float | None]:
    """Pine ta.rma seed (SMA of first length values), then Wilder smoothing."""
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    current = sum(values[:length]) / length
    out[length - 1] = current
    for i in range(length, len(values)):
        current = (current * (length - 1) + values[i]) / length
        out[i] = current
    return out


def _leg_update(candles: list[Candle], index: int, size: int, current_leg: int) -> tuple[int, int | None, str | None]:
    """Exact LuxAlgo leg(size): high[size] > ta.highest(size), else low test."""
    if index < size:
        return current_leg, None, None
    pivot_index = index - size
    window = candles[index - size + 1:index + 1]
    new_leg = current_leg
    if candles[pivot_index].high > max(c.high for c in window):
        new_leg = 0  # BEARISH_LEG
    elif candles[pivot_index].low < min(c.low for c in window):
        new_leg = 1  # BULLISH_LEG
    if new_leg == current_leg:
        return current_leg, None, None
    side = "high" if new_leg == 0 else "low"
    return new_leg, pivot_index, side


def build_active_order_blocks(candles: list[Candle]) -> dict[str, list[OrderBlock]]:
    """Reconstruct all active Internal + Swing OBs from supplied LuxAlgo code.

    Uses default source inputs: ATR(200), pivot lengths 5/50, High/Low
    mitigation, colored style, both OB families enabled, confluence filter off.
    Each family retains the latest 100 OBs exactly as the Pine arrays do.
    """
    result: dict[str, list[OrderBlock]] = {"BUY": [], "SELL": []}
    if len(candles) < ATR_LENGTH + SWING_PIVOT_LENGTH + 2:
        return result

    tr = true_ranges(candles)
    atr = rma(tr, ATR_LENGTH)
    parsed_highs: list[float] = []
    parsed_lows: list[float] = []
    for i, candle in enumerate(candles):
        high_volatility = atr[i] is not None and (candle.high - candle.low) >= 2.0 * float(atr[i])
        parsed_highs.append(candle.low if high_volatility else candle.high)
        parsed_lows.append(candle.high if high_volatility else candle.low)

    legs = {"INTERNAL": 0, "SWING": 0}
    trackers: dict[tuple[str, str], dict[str, Any]] = {
        (family, side): {"level": None, "crossed": False, "index": None}
        for family in ("INTERNAL", "SWING") for side in ("high", "low")
    }
    blocks: dict[str, list[OrderBlock]] = {
        "INTERNAL_BUY": [], "INTERNAL_SELL": [],
        "SWING_BUY": [], "SWING_SELL": [],
    }

    def add_block(family: str, direction: str, pivot_index: int, current_index: int) -> None:
        # Pine array.slice(pivot.barIndex, bar_index) excludes current bar.
        if pivot_index >= current_index:
            return
        if direction == "SELL":
            segment = parsed_highs[pivot_index:current_index]
            if not segment:
                return
            source_index = pivot_index + segment.index(max(segment))
        else:
            segment = parsed_lows[pivot_index:current_index]
            if not segment:
                return
            source_index = pivot_index + segment.index(min(segment))
        block = OrderBlock(
            high=parsed_highs[source_index], low=parsed_lows[source_index],
            time=candles[source_index].time, direction=direction, family=family,
            created_at=candles[current_index].time,
        )
        key = f"{family}_{direction}"
        blocks[key].insert(0, block)
        if len(blocks[key]) > MAX_ORDER_BLOCKS_PER_TYPE:
            blocks[key].pop()

    for i, candle in enumerate(candles):
        # Pine calls getCurrentStructure(swing) before getCurrentStructure(internal).
        for family, size in (("SWING", SWING_PIVOT_LENGTH), ("INTERNAL", INTERNAL_PIVOT_LENGTH)):
            new_leg, pivot_index, side = _leg_update(candles, i, size, legs[family])
            if pivot_index is not None and side is not None:
                legs[family] = new_leg
                tracker = trackers[(family, side)]
                tracker.update(level=(candles[pivot_index].high if side == "high" else candles[pivot_index].low),
                               crossed=False, index=pivot_index)

        # Pine displayStructure(true) executes Internal before Swing.
        for family in ("INTERNAL", "SWING"):
            high_tracker = trackers[(family, "high")]
            high_level = high_tracker["level"]
            previous_close = candles[i - 1].close if i else None
            if (high_level is not None and not high_tracker["crossed"] and previous_close is not None
                    and previous_close <= high_level < candle.close):
                high_tracker["crossed"] = True
                pivot_index = int(high_tracker["index"])
                internal_swing_high_equal = trackers[("INTERNAL", "high")]["level"] == trackers[("SWING", "high")]["level"]
                if family != "INTERNAL" or not internal_swing_high_equal:
                    add_block(family, "BUY", pivot_index, i)

            low_tracker = trackers[(family, "low")]
            low_level = low_tracker["level"]
            if (low_level is not None and not low_tracker["crossed"] and previous_close is not None
                    and previous_close >= low_level > candle.close):
                low_tracker["crossed"] = True
                pivot_index = int(low_tracker["index"])
                internal_swing_low_equal = trackers[("INTERNAL", "low")]["level"] == trackers[("SWING", "low")]["level"]
                if family != "INTERNAL" or not internal_swing_low_equal:
                    add_block(family, "SELL", pivot_index, i)

        # Exact source default mitigation: High/Low; remove only crossed blocks.
        for key in ("INTERNAL_BUY", "SWING_BUY"):
            blocks[key] = [b for b in blocks[key] if not (candle.low < b.low)]
        for key in ("INTERNAL_SELL", "SWING_SELL"):
            blocks[key] = [b for b in blocks[key] if not (candle.high > b.high)]

    result["BUY"] = blocks["INTERNAL_BUY"] + blocks["SWING_BUY"]
    result["SELL"] = blocks["INTERNAL_SELL"] + blocks["SWING_SELL"]
    return result


def block_touch(candle: Candle, block: OrderBlock) -> bool:
    # Any wick/body overlap, including a one-tick or exact boundary touch.
    if candle.time < block.time:
        return False
    return candle.high >= block.lower and candle.low <= block.upper


def collect_touched_order_blocks(
    candles: list[Candle], blocks: dict[str, list[OrderBlock]],
) -> dict[str, dict[str, tuple[OrderBlock, int]]]:
    """Collect every active OB touched by any of the latest three closed candles."""
    touched: dict[str, dict[str, tuple[OrderBlock, int]]] = {"BUY": {}, "SELL": {}}
    for candle in candles[-3:]:
        for direction in ("BUY", "SELL"):
            for block in blocks[direction]:
                if block_touch(candle, block):
                    previous = touched[direction].get(block.key)
                    if previous is None or candle.time > previous[1]:
                        touched[direction][block.key] = (block, candle.time)
    return touched


def detect_opposing_ob_conflict(
    candles: list[Candle], blocks: dict[str, list[OrderBlock]],
) -> bool:
    """A BUY and a SELL OB touch in the same 3-candle window cancels both signals."""
    touched = collect_touched_order_blocks(candles, blocks)
    return bool(touched["BUY"] and touched["SELL"])


def detect_btc_signals(candles: list[Candle], blocks: dict[str, list[OrderBlock]]) -> dict[str, dict[str, Any]]:
    if len(candles) < ATR_LENGTH + SWING_PIVOT_LENGTH + 2:
        raise RuntimeError(f"Insufficient BTC history for SMC: {len(candles)} closed 15m candles")
    touched = collect_touched_order_blocks(candles, blocks)
    # Opposing active Order Blocks touched in this same 3-candle window cancel
    # the whole setup. This check is before per-block cooldown filtering.
    if touched["BUY"] and touched["SELL"]:
        return {}

    signals: dict[str, dict[str, Any]] = {}
    for direction in ("BUY", "SELL"):
        direction_hits = touched[direction]
        if not direction_hits:
            continue
        latest_touch_time = max(hit[1] for hit in direction_hits.values())
        latest_keys = sorted(key for key, hit in direction_hits.items() if hit[1] == latest_touch_time)
        signature_payload = f"{direction}|{latest_touch_time}|{'|'.join(latest_keys)}"
        signature = hashlib.sha256(signature_payload.encode("utf-8")).hexdigest()
        signals[direction] = {
            "direction": direction,
            "signal_candle_time": latest_touch_time,
            "signature": signature,
            "active_ob_count": len(blocks[direction]),
            "touched_ob_count": len(direction_hits),
            "touched_ob_keys": sorted(direction_hits),
        }
    return signals


def eligible_touched_order_blocks(
    touched_keys: list[str], cooldowns: dict[str, int], now_ms: int, active_keys: set[str],
) -> list[str]:
    """Only touched, active OBs whose own two-hour cooldown has expired are eligible."""
    return sorted({key for key in touched_keys
                   if key in active_keys and now_ms >= int(cooldowns.get(key, 0) or 0)})



def serialize_blocks(blocks: dict[str, list[OrderBlock]]) -> dict[str, list[dict[str, Any]]]:
    return {direction: [
        {"high": b.high, "low": b.low, "time": b.time, "direction": b.direction,
         "family": b.family, "created_at": b.created_at}
        for b in rows
    ] for direction, rows in blocks.items()}


def deserialize_blocks(payload: dict[str, Any]) -> dict[str, list[OrderBlock]]:
    result: dict[str, list[OrderBlock]] = {"BUY": [], "SELL": []}
    for direction in ("BUY", "SELL"):
        for row in payload.get(direction, []):
            try:
                result[direction].append(OrderBlock(
                    high=float(row["high"]), low=float(row["low"]),
                    time=int(row["time"]), direction=direction,
                    family=str(row["family"]), created_at=int(row.get("created_at", row["time"])),
                ))
            except (KeyError, TypeError, ValueError):
                continue
    return result


def merge_persistent_blocks(rebuilt: dict[str, list[OrderBlock]], state_section: dict[str, Any],
                             candles: list[Candle]) -> dict[str, list[OrderBlock]]:
    """Preserve long-lived active OBs across API history-window rollovers.

    New candles invalidate previously persisted blocks using LuxAlgo's High/Low
    mitigation. Freshly reconstructed blocks are merged by creation candle.
    The 100-entry source-array cap is then applied independently per family/side.
    """
    previous = deserialize_blocks(state_section.get("active_order_blocks", {}))
    last_processed = int(state_section.get("last_processed_candle_time", 0) or 0)
    new_candles = [c for c in candles if c.time > last_processed] if last_processed else []
    if last_processed and candles and candles[0].time > last_processed + INTERVAL_MS:
        LOG.warning("BTC candle history gap detected after %s; rebuilding active OB state from available history", last_processed)
        previous = {"BUY": [], "SELL": []}
        last_processed = 0
        new_candles = []

    for candle in new_candles:
        previous["BUY"] = [b for b in previous["BUY"] if not (candle.low < b.low)]
        previous["SELL"] = [b for b in previous["SELL"] if not (candle.high > b.high)]

    merged: dict[str, list[OrderBlock]] = {"BUY": [], "SELL": []}
    for direction in ("BUY", "SELL"):
        candidates = list(previous[direction])
        if not last_processed:
            candidates.extend(rebuilt[direction])
        else:
            candidates.extend(b for b in rebuilt[direction] if b.created_at > last_processed)
        unique = {b.key: b for b in candidates}
        # The Pine source retains at most 100 blocks in each family/direction array.
        for family in ("INTERNAL", "SWING"):
            family_rows = sorted(
                (b for b in unique.values() if b.family == family and b.direction == direction),
                key=lambda b: (b.created_at, b.time, b.key), reverse=True,
            )[:MAX_ORDER_BLOCKS_PER_TYPE]
            merged[direction].extend(family_rows)
    state_section["active_order_blocks"] = serialize_blocks(merged)
    if candles:
        state_section["last_processed_candle_time"] = candles[-1].time
    return merged

def fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def top_movers(instruments: list[dict[str, Any]], tickers: dict[str, dict[str, Any]],
               btc_symbol: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    market_rows: dict[str, dict[str, Any]] = {}
    for row in instruments:
        symbol = str(row.get("symbol", "")).upper()
        if not symbol or symbol == btc_symbol:
            continue
        pair = str(row.get("pair", "")).upper()
        base_asset = pair.split(":", 1)[0] if pair else ""
        # BTC is reported separately; do not repeat other BTC-denominated BTC contracts.
        if base_asset in {"XBT", "BTC"} or (not base_asset and ("PF_XBTUSD" in symbol or "PI_XBTUSD" in symbol or "BTCUSD" in symbol)):
            continue
        market_rows[symbol] = row
    buy: list[dict[str, Any]] = []
    sell: list[dict[str, Any]] = []
    for symbol in sorted(market_rows):
        change = ticker_change_24h(tickers.get(symbol))
        if change is None:
            continue
        item = {"symbol": symbol, "change24h": change, "direction": "BUY" if change > 0 else "SELL"}
        if change > 0:
            buy.append(item)
        elif change < 0:
            sell.append(item)
    buy.sort(key=lambda x: x["change24h"], reverse=True)
    sell.sort(key=lambda x: x["change24h"])
    return buy[:TOP_N], sell[:TOP_N]


def fetch_hourly_change(symbol: str) -> tuple[str, float | None]:
    try:
        candles = fetch_candles(symbol, resolution="1h", count=4)
        return symbol, change_1h_from_hourly(candles)
    except Exception as exc:
        LOG.warning("Hourly change unavailable for %s: %s", symbol, exc)
        return symbol, None


def add_hourly_changes(items: list[dict[str, Any]]) -> None:
    symbols = sorted({str(item["symbol"]) for item in items})
    if not symbols:
        return
    changes: dict[str, float | None] = {}
    with ThreadPoolExecutor(max_workers=min(WORKERS, len(symbols))) as pool:
        futures = {pool.submit(fetch_hourly_change, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol, value = future.result()
            changes[symbol] = value
    for item in items:
        item["change1h"] = changes.get(item["symbol"])


def signal_line(symbol: str, direction: str, change24h: float | None, change1h: float | None) -> str:
    dot = "🟢" if direction == "BUY" else "🔴"
    return f"{dot} {symbol} | {direction} | 24h: {fmt_pct(change24h)} | 1h: {fmt_pct(change1h)}"


def build_report(btc_symbol: str, signals: dict[str, dict[str, Any]], btc_24h: float | None,
                 btc_1h: float | None, buy_items: list[dict[str, Any]],
                 sell_items: list[dict[str, Any]]) -> str:
    lines = ["SCANNER 8 | KRAKEN FUTURES | BTC SMC ORDER BLOCK SIGNAL",
             f"BTC: {btc_symbol} | 24h: {fmt_pct(btc_24h)} | 1h: {fmt_pct(btc_1h)}", ""]
    for direction in ("BUY", "SELL"):
        if direction not in signals:
            continue
        dot = "🟢" if direction == "BUY" else "🔴"
        detail = signals[direction]
        lines.append(f"{dot} BTC SIGNAL: {direction}")
        lines.append(f"SMC confirmation: active Internal/Swing OB wick or body touch in the last 3 closed 15m candles")
        lines.append(f"Active {direction} OBs: {detail['active_ob_count']} | Touched OBs: {detail['touched_ob_count']}")
        lines.append(f"Signal candle close: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(detail['signal_candle_time'] / 1000))}")
        lines.append("")
        selected = buy_items if direction == "BUY" else sell_items
        lines.append(f"TOP {TOP_N} KRAKEN FUTURES MOVERS — {direction} (ranked by 24h change):")
        if not selected:
            lines.append("No qualifying markets with a directional 24h move are currently available.")
        else:
            for rank, item in enumerate(selected, 1):
                dot_coin = "🟢" if direction == "BUY" else "🔴"
                lines.append(f"{rank:02d}. {dot_coin} {item['symbol']} | 24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")
        lines.append("")
    lines.append("SCAN STATUS: BTC-only SMC analysis | 15m closed candles | independent 2-hour cooldown per Order Block.")
    return "\n".join(lines).strip()


def send_telegram(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram credentials missing; report is logged but cooldown is not started")
        LOG.info("REPORT\n%s", message)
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
    for chunk in chunks:
        response = SESSION.post(url, json={"chat_id": chat_id, "text": chunk,
                                          "disable_web_page_preview": True}, timeout=30)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {result}")
    return True


def load_state() -> dict[str, Any]:
    defaults = {"order_block_cooldowns_ms": {},
                "active_order_blocks": {"BUY": [], "SELL": []},
                "last_processed_candle_time": 0}
    if not STATE_PATH.exists():
        return {"schema_version": 1, STATE_KEY: defaults}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read state file {STATE_PATH}: {exc}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    section = state.setdefault(STATE_KEY, {})
    for key, value in defaults.items():
        section.setdefault(key, value)
    state["schema_version"] = 1
    return state


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(STATE_PATH)


def run() -> int:
    state = load_state()
    section = state[STATE_KEY]
    instruments = get_instruments()
    tickers = get_tickers()
    btc_symbol = pick_btc_symbol(instruments)
    btc_candles = fetch_candles(btc_symbol, resolution="15m", count=CANDLE_LIMIT)
    if len(btc_candles) < ATR_LENGTH + SWING_PIVOT_LENGTH + 2:
        raise RuntimeError(f"Insufficient closed BTC 15m candles: {len(btc_candles)}")

    now_ms = reference_now_ms()
    last_closed = btc_candles[-1]
    candle_delay = max(0, now_ms - (last_closed.time + INTERVAL_MS))
    rebuilt_blocks = build_active_order_blocks(btc_candles)
    active_blocks = merge_persistent_blocks(rebuilt_blocks, section, btc_candles)
    if candle_delay > INTERVAL_MS:
        LOG.warning("BTC data delay is %.1f minutes; latest closed 15m candle is stale", candle_delay / 60000)
        # Do not issue a new signal from stale BTC data.
        signals: dict[str, dict[str, Any]] = {}
    else:
        signals = detect_btc_signals(btc_candles, active_blocks)

    active_buy = len(active_blocks["BUY"])
    active_sell = len(active_blocks["SELL"])
    LOG.info("BTC_SCAN symbol=%s closed_candles=%s latest_closed=%s delay_min=%.1f buy_signal=%s sell_signal=%s",
             btc_symbol, len(btc_candles), last_closed.time, candle_delay / 60000,
             "BUY" in signals, "SELL" in signals)
    LOG.info("ACTIVE_OB_COUNTS buy=%s sell=%s", active_buy, active_sell)

    if not signals:
        if detect_opposing_ob_conflict(btc_candles, active_blocks):
            LOG.info("OPPOSING_OB_CONFLICT: BUY and SELL Order Blocks were both touched in the latest three closed BTC candles; no signal issued")
        else:
            LOG.info("No eligible BTC SMC Order Block contact signal on the latest three closed 15m candles")
        save_state(state)
        return 0

    # Individual cooldown for every Order Block, not a global report cooldown.
    cooldowns = section.setdefault("order_block_cooldowns_ms", {})
    active_keys = {block.key for direction in ("BUY", "SELL") for block in active_blocks[direction]}
    cooldowns = {key: int(until) for key, until in cooldowns.items() if key in active_keys}
    section["order_block_cooldowns_ms"] = cooldowns

    report_signals: dict[str, dict[str, Any]] = {}
    for direction, item in signals.items():
        eligible_keys = eligible_touched_order_blocks(
            item["touched_ob_keys"], cooldowns, now_ms, active_keys
        )
        if not eligible_keys:
            continue
        report_item = dict(item)
        report_item["touched_ob_keys"] = eligible_keys
        report_item["touched_ob_count"] = len(eligible_keys)
        report_signals[direction] = report_item

    if not report_signals:
        LOG.info("All touched BTC Order Blocks are within their own two-hour cooldowns; other blocks remain eligible")
        save_state(state)
        return 0

    buy_items, sell_items = top_movers(instruments, tickers, btc_symbol)
    add_hourly_changes(buy_items + sell_items)
    btc_24h = ticker_change_24h(tickers.get(btc_symbol))
    btc_1h = change_1h_from_15m(btc_candles)
    message = build_report(btc_symbol, report_signals, btc_24h, btc_1h, buy_items, sell_items)
    sent = send_telegram(message)
    if sent:
        sent_at = reference_now_ms()
        cooled_blocks = 0
        for item in report_signals.values():
            for block_key in item["touched_ob_keys"]:
                cooldowns[block_key] = sent_at + COOLDOWN_MS
                cooled_blocks += 1
        section["last_reported_at_ms"] = sent_at
        LOG.info("FINAL_REPORT_SENT directions=%s per_block_cooldowns_started=%s duration_minutes=120",
                 ",".join(report_signals), cooled_blocks)
    else:
        LOG.warning("Report was not delivered to Telegram; per-Order-Block cooldowns were not started")
    save_state(state)
    return 0


def _self_test() -> None:
    # Wick/body touch and exact boundary contact.
    ob = OrderBlock(high=105.0, low=100.0, time=0, direction="BUY", family="INTERNAL", created_at=0)
    assert block_touch(Candle(0, 108, 110, 104, 107), ob)  # wick only
    assert block_touch(Candle(0, 99, 102, 98, 101), ob)    # body overlap
    assert block_touch(Candle(0, 106, 107, 105, 106), ob)  # exact boundary
    assert not block_touch(Candle(0, 106, 108, 105.01, 107), ob)
    assert not block_touch(Candle(1, 108, 110, 104, 107), OrderBlock(105, 100, 2, "BUY", "SWING", 2))

    # Opposing BUY and SELL OB contacts in the same latest-three-candle window cancel.
    bars = [Candle(i * INTERVAL_MS, 100, 101, 99, 100) for i in range(300)]
    buy_ob = OrderBlock(101, 99, bars[-3].time, "BUY", "INTERNAL", bars[-3].time)
    sell_ob = OrderBlock(100, 98, bars[-3].time, "SELL", "SWING", bars[-3].time)
    opposing = {"BUY": [buy_ob], "SELL": [sell_ob]}
    assert block_touch(bars[-1], buy_ob) and block_touch(bars[-1], sell_ob)
    assert detect_opposing_ob_conflict(bars, opposing)
    assert detect_btc_signals(bars, opposing) == {}

    # Independent OB cooldowns: one cooled box does not block another box.
    cooldowns = {buy_ob.key: 50_000}
    assert eligible_touched_order_blocks([buy_ob.key, "other"], cooldowns, 1_000,
                                         {buy_ob.key, "other"}) == ["other"]
    assert eligible_touched_order_blocks([buy_ob.key], cooldowns, 50_000,
                                         {buy_ob.key}) == [buy_ob.key]
    # If only one direction is touched, its signal remains valid.
    assert set(detect_btc_signals(bars, {"BUY": [buy_ob], "SELL": []})) == {"BUY"}

    # Wilder ATR seed and 1h return calculations.
    assert rma([1.0, 2.0, 3.0], 2) == [None, 1.5, 2.25]
    hourly = [Candle(0, 100, 101, 99, 100), Candle(HOUR_MS, 100, 111, 99, 110)]
    assert abs((change_1h_from_hourly(hourly) or 0) - 10.0) < 1e-9

    # Directional rankings: BUY strongest gain first; SELL largest drop first.
    rows = [
        {"symbol": "A", "change24h": 4.0}, {"symbol": "B", "change24h": 9.0},
        {"symbol": "C", "change24h": -2.0}, {"symbol": "D", "change24h": -8.0},
    ]
    assert [x["symbol"] for x in sorted([x for x in rows if x["change24h"] > 0], key=lambda x: x["change24h"], reverse=True)] == ["B", "A"]
    assert [x["symbol"] for x in sorted([x for x in rows if x["change24h"] < 0], key=lambda x: x["change24h"])] == ["D", "C"]
    print("Scanner 8 self-tests: OK")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        try:
            sys.exit(run())
        except Exception:
            LOG.exception("Scanner 8 execution failed")
            sys.exit(1)
