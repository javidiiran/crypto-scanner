#!/usr/bin/env python3
"""Scanner 5 - Kraken Futures, 15m B-Xtrender + LuxAlgo SMC zones."""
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
STATE_PATH = Path("state.json")

# Locked strategy settings — B-Xtrender @Puppytherapy source defaults.
SHORT_L1, SHORT_L2, SHORT_L3 = 5, 20, 15
T3_LENGTH = 5
MAX_CANDLE_AGE_MS = INTERVAL_MS

# LuxAlgo Smart Money Concepts [LuxAlgo] confirmation settings.
# Both internal (5-bar) and swing (50-bar) Order Blocks are tracked.
SMC_INTERNAL_PIVOT_LENGTH = 5
SMC_SWING_PIVOT_LENGTH = 50
SMC_OB_ATR_LENGTH = 200
SMC_OB_MAX_ZONES_PER_SIDE = 100
SMC_FVG_AUTO_THRESHOLD = True
SMC_CONFIRM_BARS = 6

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner5")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner5/1.0", "Accept": "application/json"})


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
    candidates = [s for s in symbols if "XBT" in s and (s.startswith("PF_") or s.startswith("PI_") or s.startswith("FI_") or s.startswith("FF_"))]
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
    # Exclude the currently forming 15-minute candle. All decisions use closed bars only.
    now_ms = int(time.time() * 1000)
    candles = [c for c in candles if c.time + INTERVAL_MS <= now_ms]
    # Remove duplicate timestamps, keeping the latest row.
    unique: dict[int, Candle] = {c.time: c for c in candles}
    return [unique[k] for k in sorted(unique)]


def candle_is_stale(candle: Candle, now_ms: int | None = None) -> bool:
    """A closed candle is stale only after it has been closed for over 15 minutes."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    closed_at = candle.time + INTERVAL_MS
    return now_ms - closed_at > MAX_CANDLE_AGE_MS or closed_at > now_ms


def ema(values: list[float], length: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (length + 1.0)
    out = [values[0]]
    for value in values[1:]:
        out.append(alpha * value + (1.0 - alpha) * out[-1])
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


def rma(values: list[float | None], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    valid = [i for i, v in enumerate(values) if v is not None]
    if len(valid) < length:
        return out
    # Wilder's RMA is seeded by the SMA of the first length non-na values.
    seed_indices = valid[:length]
    seed_i = seed_indices[-1]
    prev = sum(float(values[i]) for i in seed_indices) / length
    out[seed_i] = prev
    valid_set = set(valid)
    for i in range(seed_i + 1, len(values)):
        if i in valid_set:
            prev = (prev * (length - 1) + float(values[i])) / length
            out[i] = prev
        else:
            out[i] = prev
    return out


def rsi(values: list[float], length: int) -> list[float | None]:
    """TradingView-style RSI using Wilder RMA; returns None before warm-up."""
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
    def value(g: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if g > 0 else 50.0
        if g == 0:
            return 0.0
        rs = g / loss
        return 100.0 - 100.0 / (1.0 + rs)
    out[length] = value(avg_gain, avg_loss)
    for i in range(length + 1, n):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length
        out[i] = value(avg_gain, avg_loss)
    return out


def bxt_main_line(candles: list[Candle]) -> list[float | None]:
    """Reproduce the Pine v4 B-Xtrender main line: T3(RSI(EMA5-EMA20, 15)-50, 5)."""
    closes = [c.close for c in candles]
    if not closes:
        return []
    ema_fast = ema(closes, SHORT_L1)
    ema_slow = ema(closes, SHORT_L2)
    spread = [a - b for a, b in zip(ema_fast, ema_slow)]
    spread_rsi = rsi(spread, SHORT_L3)
    short_x = [None if value is None else value - 50.0 for value in spread_rsi]

    # Original Pine T3: six EMA stages, b=0.7, then xe6/xe5/xe4/xe3.
    stages: list[list[float | None]] = []
    current: list[float | None] = list(short_x)
    for _ in range(6):
        current = ema_nullable(current, T3_LENGTH)
        stages.append(current)

    b = 0.7
    c1 = -(b ** 3)
    c2 = 3 * (b ** 2) + 3 * (b ** 3)
    c3 = -6 * (b ** 2) - 3 * b - 3 * (b ** 3)
    c4 = 1 + 3 * b + (b ** 3) + 3 * (b ** 2)
    result: list[float | None] = []
    for i in range(len(candles)):
        xe6, xe5, xe4, xe3 = (stages[j][i] for j in (5, 4, 3, 2))
        if any(value is None for value in (xe6, xe5, xe4, xe3)):
            result.append(None)
        else:
            result.append(
                c1 * float(xe6) + c2 * float(xe5) +
                c3 * float(xe4) + c4 * float(xe3)
            )
    return result


def bxt_slope_reversal(values: list[float | None]) -> str | None:
    """Use the two consecutive slopes formed by the last three CLOSED bars."""
    if len(values) < 3 or any(value is None for value in values[-3:]):
        return None
    older, middle, latest = (float(value) for value in values[-3:])
    first_slope = middle - older
    second_slope = latest - middle
    # Signal only on a non-aligned slope reversal (opposite slope signs).
    # Rising then falling is SELL; falling then rising is BUY.
    if first_slope > 0.0 and second_slope < 0.0:
        return "SELL"
    if first_slope < 0.0 and second_slope > 0.0:
        return "BUY"
    return None


def bxt_latest_color(values: list[float | None]) -> str | None:
    """Pine line color on the latest closed candle; used only as BTC alt filter."""
    if len(values) < 2 or values[-1] is None or values[-2] is None:
        return None
    return "GREEN" if float(values[-1]) > float(values[-2]) else "RED"


@dataclass
class SMCZone:
    top: float
    bottom: float
    bullish: bool
    kind: str
    created_index: int


def _rma_series(values: list[float], length: int) -> list[float | None]:
    """Wilder moving average with TradingView ta.rma seeding."""
    out: list[float | None] = [None] * len(values)
    if len(values) < length:
        return out
    previous = sum(values[:length]) / length
    out[length - 1] = previous
    for i in range(length, len(values)):
        previous = (previous * (length - 1) + values[i]) / length
        out[i] = previous
    return out


def _atr_series(candles: list[Candle], length: int) -> list[float | None]:
    true_ranges: list[float] = []
    for i, candle in enumerate(candles):
        if i == 0:
            true_ranges.append(candle.high - candle.low)
        else:
            previous_close = candles[i - 1].close
            true_ranges.append(max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            ))
    return _rma_series(true_ranges, length)


def _smc_atr(candles: list[Candle], length: int) -> list[float | None]:
    return _atr_series(candles, length)


def _smc_pivot_levels(candles: list[Candle], length: int) -> tuple[list[float | None], list[float | None]]:
    """Replay LuxAlgo leg(size) pivots and expose the latest swing levels per bar."""
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    high_levels: list[float | None] = [None] * len(candles)
    low_levels: list[float | None] = [None] * len(candles)
    leg = 0  # LuxAlgo BEARISH_LEG
    latest_high: float | None = None
    latest_low: float | None = None
    for i in range(len(candles)):
        new_high = new_low = False
        if i >= length:
            pivot_index = i - length
            recent_highs = highs[i - length + 1:i + 1]
            recent_lows = lows[i - length + 1:i + 1]
            new_low = lows[pivot_index] < min(recent_lows)
            new_high = highs[pivot_index] > max(recent_highs)
        old_leg = leg
        # Pine's ternary tests the low pivot first, then the high pivot.
        if new_low:
            leg = 1
        elif new_high:
            leg = 0
        if leg != old_leg:
            pivot_index = i - length
            if leg == 1:
                latest_low = lows[pivot_index]
            else:
                latest_high = highs[pivot_index]
        high_levels[i] = latest_high
        low_levels[i] = latest_low
    return high_levels, low_levels


def _smc_order_blocks(candles: list[Candle], pivot_length: int, kind: str) -> list[SMCZone]:
    """Replay LuxAlgo's leg/pivot, structure-break, OB storage and mitigation.

    The source's leg(size) compares high[size]/low[size] with the most recent
    `size` bars, then records the pivot at that offset when the leg changes.
    On a close crossover/crossunder of the latest pivot, storeOrdeBlock selects
    the max parsed-high (bearish) or min parsed-low (bullish) between the pivot
    index and the current bar (current bar excluded), then stores that candle's
    parsed high/low. Internal and swing arrays are replayed independently.
    """
    n = len(candles)
    if n < pivot_length + 3:
        return []
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes = [c.close for c in candles]
    atr = _smc_atr(candles, SMC_OB_ATR_LENGTH)

    parsed_high: list[float] = []
    parsed_low: list[float] = []
    for i, c in enumerate(candles):
        vol = atr[i]
        if vol is not None and (c.high - c.low) >= 2.0 * vol:
            parsed_high.append(c.low)
            parsed_low.append(c.high)
        else:
            parsed_high.append(c.high)
            parsed_low.append(c.low)

    zones: list[SMCZone] = []
    latest_high_pivot: int | None = None
    latest_low_pivot: int | None = None
    high_crossed = False
    low_crossed = False
    leg = 0  # LuxAlgo initializes leg to 0 (bearish)
    previous_close: float | None = None
    swing_high_levels, swing_low_levels = (
        _smc_pivot_levels(candles, SMC_SWING_PIVOT_LENGTH)
        if kind == "INTERNAL_OB" else ([], [])
    )

    for i in range(n):
        # Exact leg(size) window: high/low `size` bars back versus the latest
        # `size` bars including this candle; not a symmetric ta.pivothigh.
        new_leg_high = False
        new_leg_low = False
        if i >= pivot_length:
            pivot_index = i - pivot_length
            recent_highs = highs[i - pivot_length + 1:i + 1]
            recent_lows = lows[i - pivot_length + 1:i + 1]
            new_leg_high = highs[pivot_index] > max(recent_highs)
            new_leg_low = lows[pivot_index] < min(recent_lows)

        old_leg = leg
        previous_high_level = (highs[latest_high_pivot]
                                if latest_high_pivot is not None else None)
        previous_low_level = (lows[latest_low_pivot]
                              if latest_low_pivot is not None else None)
        if new_leg_low:
            leg = 1
        elif new_leg_high:
            leg = 0
        new_pivot = leg != old_leg
        if new_pivot:
            pivot_index = i - pivot_length
            if leg == 1:
                latest_low_pivot = pivot_index
                low_crossed = False
            else:
                latest_high_pivot = pivot_index
                high_crossed = False

        # Internal structure's default confluence filter is OFF. Its remaining
        # extraCondition requires the internal pivot to differ from swing pivot.
        if kind == "INTERNAL_OB":
            # Match the source's internal-vs-swing pivot extraCondition.
            swing_high = swing_high_levels[i]
            swing_low = swing_low_levels[i]
        else:
            swing_high = swing_low = None

        if (latest_high_pivot is not None and not high_crossed
                and previous_close is not None
                and previous_high_level is not None
                and previous_close <= previous_high_level
                and closes[i] > highs[latest_high_pivot]
                and (kind != "INTERNAL_OB" or highs[latest_high_pivot] != swing_high)):
            candidates = range(latest_high_pivot, i)  # Pine slice excludes bar_index
            if candidates:
                chosen = max(candidates, key=lambda j: parsed_high[j])
                zones.insert(0, SMCZone(
                    top=max(parsed_high[chosen], parsed_low[chosen]),
                    bottom=min(parsed_high[chosen], parsed_low[chosen]),
                    bullish=False, kind=kind, created_index=i,
                ))
                bearish_count = 0
                kept: list[SMCZone] = []
                for zone in zones:
                    if not zone.bullish:
                        bearish_count += 1
                        if bearish_count > SMC_OB_MAX_ZONES_PER_SIDE:
                            continue
                    kept.append(zone)
                zones = kept
            high_crossed = True

        if (latest_low_pivot is not None and not low_crossed
                and previous_close is not None
                and previous_low_level is not None
                and previous_close >= previous_low_level
                and closes[i] < lows[latest_low_pivot]
                and (kind != "INTERNAL_OB" or lows[latest_low_pivot] != swing_low)):
            candidates = range(latest_low_pivot, i)
            if candidates:
                chosen = min(candidates, key=lambda j: parsed_low[j])
                zones.insert(0, SMCZone(
                    top=max(parsed_high[chosen], parsed_low[chosen]),
                    bottom=min(parsed_high[chosen], parsed_low[chosen]),
                    bullish=True, kind=kind, created_index=i,
                ))
                bullish_count = 0
                kept: list[SMCZone] = []
                for zone in zones:
                    if zone.bullish:
                        bullish_count += 1
                        if bullish_count > SMC_OB_MAX_ZONES_PER_SIDE:
                            continue
                    kept.append(zone)
                zones = kept
            low_crossed = True

        # Pine calls deleteOrderBlocks after structure processing, using HIGHLOW.
        candle = candles[i]
        zones = [z for z in zones if not (
            (z.bullish and candle.low < z.bottom) or
            ((not z.bullish) and candle.high > z.top)
        )]
        previous_close = closes[i]
    return zones


def _smc_fvg_zones(candles: list[Candle]) -> list[SMCZone]:
    """Calculate LuxAlgo's chart-timeframe FVG ranges and mitigation.

    Pine uses previous candle close/open for barDeltaPercent, current candle
    high/low, and high/low from two candles back. The auto threshold is the
    cumulative absolute barDeltaPercent divided by the current zero-based
    bar_index, multiplied by two. Each pair of displayed half-boxes is one
    full price range for contact testing.
    """
    n = len(candles)
    if n < 3:
        return []
    zones: list[SMCZone] = []
    cumulative_abs_delta = 0.0
    for i in range(n):
        if i >= 1 and candles[i - 1].open != 0:
            bar_delta = (candles[i - 1].close - candles[i - 1].open) / (candles[i - 1].open * 100.0)
            cumulative_abs_delta += abs(bar_delta)
        else:
            bar_delta = 0.0
        threshold = (cumulative_abs_delta / i * 2.0) if (SMC_FVG_AUTO_THRESHOLD and i > 0) else 0.0

        if i >= 2:
            middle = candles[i - 1]
            two_back = candles[i - 2]
            current = candles[i]
            if (current.low > two_back.high and middle.close > two_back.high
                    and bar_delta > threshold):
                zones.append(SMCZone(
                    top=current.low, bottom=two_back.high,
                    bullish=True, kind="FVG", created_index=i,
                ))
            if (current.high < two_back.low and middle.close < two_back.low
                    and -bar_delta > threshold):
                zones.append(SMCZone(
                    top=two_back.low, bottom=current.high,
                    bullish=False, kind="FVG", created_index=i,
                ))

        # Source deletes old gaps before drawing the current bar's new gaps.
        candle = candles[i]
        zones = [z for z in zones if not (
            (z.bullish and candle.low < z.bottom) or
            ((not z.bullish) and candle.high > z.top)
        )]
    return zones


def smc_zone_confirmation(candles: list[Candle], direction: str,
                           lookback: int = SMC_CONFIRM_BARS) -> bool:
    """Confirm against active colored Order Block/FVG rectangles only.

    No BOS/CHoCH lines are tested. All active internal/swing OB boxes and FVG
    ranges are calculated from OHLCV and retained until source-style mitigation.
    At least one of the last `lookback` closed candles must overlap a matching
    bullish (BUY) or bearish (SELL) price range.
    """
    if len(candles) < max(SMC_SWING_PIVOT_LENGTH * 2 + 3, SMC_OB_ATR_LENGTH + 5):
        return False

    zones = (
        _smc_order_blocks(candles, SMC_INTERNAL_PIVOT_LENGTH, "INTERNAL_OB") +
        _smc_order_blocks(candles, SMC_SWING_PIVOT_LENGTH, "SWING_OB") +
        _smc_fvg_zones(candles)
    )
    first_recent = max(0, len(candles) - lookback)
    want_bullish = direction == "BUY"
    for zone in zones:
        if zone.bullish != want_bullish or zone.created_index >= len(candles):
            continue
        # A box becomes available only after its creation candle closes.
        # Its creation candle must never count as a touch of that new box.
        # Check only subsequent closed candles while the box is active.
        start = max(first_recent, zone.created_index + 1)
        for i in range(start, len(candles)):
            c = candles[i]
            if c.high >= zone.bottom and c.low <= zone.top:
                return True
    return False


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
        return {"last_signal_candle_by_symbol": {}, "schema_version": 5}
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        state.setdefault("last_signal_candle_by_symbol", {})
        state["schema_version"] = 5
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


def build_report_messages(
    btc_signal: dict | None,
    btc_latest_color: str | None,
    signals: list[dict],
) -> list[str]:
    """Keep the established report style; BTC leads and gates altcoin direction."""
    messages: list[str] = []
    if btc_signal is not None:
        dot = "🟢" if btc_signal["direction"] == "BUY" else "🔴"
        messages.append(
            f"{dot} {btc_signal['symbol']} | 24h: {fmt_pct(btc_signal['change24h'])} | "
            f"1h: {fmt_pct(btc_signal['change1h'])}"
        )
    else:
        messages.append(f"BTC B-Xtrender Color: {fmt_color(btc_latest_color)}")

    buys = sorted(
        (item for item in signals if item["direction"] == "BUY"),
        key=lambda item: (item["change24h"] is None,
                          -(item["change24h"] if item["change24h"] is not None else 0.0)),
    )
    sells = sorted(
        (item for item in signals if item["direction"] == "SELL"),
        key=lambda item: (item["change24h"] is None,
                          item["change24h"] if item["change24h"] is not None else 0.0),
    )
    for item in buys + sells:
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
    # Telegram message limit is 4096 characters. Keep whole signal lines together.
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
        response = SESSION.post(url, json={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}, timeout=25)
        response.raise_for_status()
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {data}")


def analyze_market(
    symbol: str,
    tick_size: float = 0.01,
    is_bitcoin: bool = False,
    required_direction: str | None = None,
) -> tuple[str, dict]:
    """Evaluate one contract on closed bars; BTC never requires SMC confirmation."""
    try:
        candles = fetch_candles(symbol)
        line = bxt_main_line(candles)
        direction = bxt_slope_reversal(line)
        latest_color = bxt_latest_color(line)
        base_data = {
            "latest_color": latest_color,
            "line_values": line[-3:] if len(line) >= 3 else line,
        }
        if len(candles) < 80:
            return symbol, {"reason": "insufficient_history", "candle_count": len(candles),
                            "required_candles": 80, **base_data}
        if candle_is_stale(candles[-1]):
            return symbol, {"reason": "stale_candles", "candle_time": candles[-1].time,
                            **base_data}
        if direction is None:
            return symbol, {"reason": "no_slope_reversal", **base_data}
        if is_bitcoin:
            return symbol, {
                "reason": "signal", "direction": direction,
                "candle_time": candles[-1].time,
                "change1h": ticker_change_1h(candles), **base_data,
            }
        if required_direction is not None and direction != required_direction:
            return symbol, {"reason": "btc_direction_filter", "direction": direction,
                            **base_data}
        minimum_smc_history = max(
            SMC_OB_ATR_LENGTH + 5,
            SMC_SWING_PIVOT_LENGTH * 2 + 3,
            250,
        )
        if len(candles) < minimum_smc_history:
            return symbol, {"reason": "insufficient_smc_history", "candle_count": len(candles),
                            "required_candles": minimum_smc_history,
                            "direction": direction, **base_data}
        if not smc_zone_confirmation(candles, direction, lookback=SMC_CONFIRM_BARS):
            return symbol, {"reason": "no_valid_matching_smc_box_touch", "direction": direction,
                            **base_data}
        return symbol, {
            "reason": "signal", "direction": direction,
            "candle_time": candles[-1].time,
            "change1h": ticker_change_1h(candles), **base_data,
        }
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc)}


def run() -> int:
    state = load_state()
    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({str(x.get("symbol", "")).upper() for x in instruments if x.get("symbol")})
    btc_symbol = pick_btc_symbol(instruments)
    instrument_by_symbol = {str(x.get("symbol", "")).upper(): x for x in instruments}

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
        "total_markets": len(symbols), "signals": 0,
        "insufficient_history": 0, "insufficient_smc_history": 0,
        "no_slope_reversal": 0, "no_valid_matching_smc_box_touch": 0,
        "btc_direction_filter": 0, "stale_candles": 0,
        "duplicates": 0, "fetch_or_analysis_error": 0,
    }

    # BTC must be scanned first and independently, without SMC confirmation.
    btc_symbol, btc_data = analyze_market(
        btc_symbol, market_tick_size(btc_symbol), is_bitcoin=True
    )
    btc_signal: dict | None = None
    btc_latest_color = btc_data.get("latest_color")
    allowed_direction: str | None
    if btc_data.get("reason") == "signal":
        btc_signal = {
            "symbol": btc_symbol,
            **btc_data,
            "change24h": ticker_change(tickers.get(btc_symbol)),
        }
        allowed_direction = btc_signal["direction"]
    elif btc_data.get("reason") == "no_slope_reversal":
        allowed_direction = (
            "BUY" if btc_latest_color == "GREEN" else
            "SELL" if btc_latest_color == "RED" else None
        )
    else:
        # No usable BTC candle/color (stale data, insufficient history or API error).
        btc_latest_color = None
        allowed_direction = None

    LOG.info(
        "BTC_LEADER symbol=%s direction=%s latest_color=%s reason=%s line_values=%s",
        btc_symbol, btc_data.get("direction"), btc_latest_color,
        btc_data.get("reason"), btc_data.get("line_values"),
    )
    if btc_data.get("reason") != "signal":
        reason = btc_data.get("reason", "fetch_or_analysis_error")
        diagnostics[reason] = diagnostics.get(reason, 0) + 1

    found: list[dict] = []
    alt_symbols = [symbol for symbol in symbols if symbol != btc_symbol]
    if allowed_direction is not None:
        workers = max(2, min(12, int(os.getenv("SCAN_WORKERS", "8"))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    analyze_market,
                    symbol,
                    market_tick_size(symbol),
                    False,
                    allowed_direction,
                ): symbol
                for symbol in alt_symbols
            }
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
                if state["last_signal_candle_by_symbol"].get(symbol) == candle_time:
                    diagnostics["duplicates"] += 1
                    continue
                found.append({
                    "symbol": symbol, **data,
                    "change24h": ticker_change(tickers.get(symbol)),
                })
    else:
        LOG.warning("BTC latest B-Xtrender line color unavailable; altcoin scan skipped.")

    # Prevent duplicate BTC alerts while preserving its independent trigger.
    if btc_signal is not None:
        btc_candle_time = int(btc_signal["candle_time"])
        now_ms = int(time.time() * 1000)
        if (now_ms - (btc_candle_time + INTERVAL_MS) > MAX_CANDLE_AGE_MS
                or btc_candle_time + INTERVAL_MS > now_ms):
            diagnostics["stale_candles"] += 1
            btc_signal = None
        elif state["last_signal_candle_by_symbol"].get(btc_symbol) == btc_candle_time:
            diagnostics["duplicates"] += 1
            btc_signal = None

    # Output order remains: BTC first, BUYs by highest 24h gain, then SELLs by
    # greatest 24h decline. Only signals aligned with BTC's direction are present.
    buys = sorted(
        (item for item in found if item["direction"] == "BUY"),
        key=lambda item: (item["change24h"] is None,
                          -(item["change24h"] if item["change24h"] is not None else 0.0)),
    )
    sells = sorted(
        (item for item in found if item["direction"] == "SELL"),
        key=lambda item: (item["change24h"] is None,
                          item["change24h"] if item["change24h"] is not None else 0.0),
    )
    report_signals = buys + sells
    report_ordered = ([btc_signal] if btc_signal is not None else []) + report_signals
    for item in report_ordered:
        state["last_signal_candle_by_symbol"][item["symbol"]] = int(item["candle_time"])

    messages = build_report_messages(btc_signal, btc_latest_color, report_signals)
    diagnostics["signals"] = len(report_ordered)
    LOG.info(
        "SCAN_DIAGNOSTICS btc_allowed_direction=%s workers=%s %s",
        allowed_direction,
        max(2, min(12, int(os.getenv("SCAN_WORKERS", "8")))),
        " ".join(f"{key}={value}" for key, value in diagnostics.items()),
    )
    if not report_ordered:
        messages.append("No confirmed signals in this scan.")
    header = "Scanner 5 | Kraken Futures | 15m"
    send_telegram("\n".join([header] + messages))
    save_state(state)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        LOG.exception("Scanner 5 failed")
        sys.exit(1)
