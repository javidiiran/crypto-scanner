#!/usr/bin/env python3
"""Scanner 6 - Kraken Futures, 15m B-Xtrender Color + B-Xtrender Trend confirmation."""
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


def bxt_trend_histogram_values(candles: list[Candle]) -> list[float | None]:
    """Original B-Xtrender Trend histogram: RSI(EMA(close, 20), 15) - 50."""
    closes = [c.close for c in candles]
    if not closes:
        return []
    long_ema = ema(closes, LONG_L1)
    long_rsi = rsi(long_ema, LONG_L2)
    return [None if value is None else value - 50.0 for value in long_rsi]


def bxt_trend_histogram_colors(values: list[float | None]) -> list[str | None]:
    """Exact B-Xtrender Trend histogram colors (lime/green/red/dark-red)."""
    colors: list[str | None] = [None] * len(values)
    for i in range(1, len(values)):
        current, previous = values[i], values[i - 1]
        if current is None or previous is None:
            continue
        rising = float(current) > float(previous)
        if float(current) > 0.0:
            colors[i] = "LIGHT_GREEN" if rising else "DARK_GREEN"
        else:
            colors[i] = "LIGHT_RED" if rising else "DARK_RED"
    return colors


def bxt_trend_confirmation(candles: list[Candle], direction: str) -> bool:
    """Confirm direction when any of the last six CLOSED Trend histogram bars matches it."""
    if len(candles) < 6:
        return False
    values = bxt_trend_histogram_values(candles)
    colors = bxt_trend_histogram_colors(values)
    recent_colors = colors[-6:]
    if direction == "BUY":
        return any(color in ("LIGHT_GREEN", "DARK_GREEN") for color in recent_colors)
    if direction == "SELL":
        return any(color in ("LIGHT_RED", "DARK_RED") for color in recent_colors)
    return False


def analyze_market(symbol: str, require_confirmation: bool = True) -> tuple[str, dict]:
    """Analyze one contract; Trend confirmation is optional for the BTC leader."""
    try:
        candles = fetch_candles(symbol)
        color_values = bxt_color_values(candles)
        color_series = bxt_color_series_from_values(color_values)
        last_two_colors = color_series[-2:] if len(color_series) >= 2 else [None, None]

        base_data = {
            "latest_two_colors": last_two_colors,
            "latest_color": color_series[-1] if color_series else None,
            "color_window": color_series[-4:],
            "latest_closed_candle_time": candles[-1].time if candles else None,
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
        if require_confirmation and not bxt_trend_confirmation(candles, direction):
            return symbol, {
                "reason": "trend_not_confirmed",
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
    elapsed_btc_candles: int | None = None,
) -> list[str]:
    """Build reports for the BTC-triggered, two-following-candle display window."""
    messages: list[str] = []

    if preferred_direction in ("BUY", "SELL") and elapsed_btc_candles is not None:
        elapsed_text = "N/A" if elapsed_btc_candles < 0 else str(elapsed_btc_candles)
        messages.append(
            f"BTC signal direction: {preferred_direction} | "
            f"Closed 15m candles since BTC signal: {elapsed_text}"
        )

    if btc_signal is not None:
        dot = "🟢" if btc_signal["direction"] == "BUY" else "🔴"
        messages.append(
            f"{dot} {btc_signal['symbol']} | 24h: {fmt_pct(btc_signal['change24h'])} | "
            f"1h: {fmt_pct(btc_signal['change1h'])}"
        )

    buys = sort_buy_signals(alt_signals)
    sells = sort_sell_signals(alt_signals)
    ordered = sells + buys if preferred_direction == "SELL" else buys + sells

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
        "trend_not_confirmed": 0,
        "stale_candles": 0,
        "duplicates": 0,
        "fetch_or_analysis_error": 0,
    }
    seen = state[STATE_KEY]

    # BTC starts (or renews) the display window with its unchanged Color pivot.
    # BTC remains exempt from the confirmation filter; altcoins require B-Xtrender Trend histogram confirmation.
    btc_symbol, btc_data = analyze_market(btc_symbol, require_confirmation=False)
    btc_signal: dict | None = None
    btc_latest_two_colors = btc_data.get("latest_two_colors", [None, None])
    btc_latest_color = btc_data.get("latest_color")
    btc_latest_candle_time = btc_data.get("latest_closed_candle_time")
    btc_reason = btc_data.get("reason", "fetch_or_analysis_error")

    if btc_reason == "signal":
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
            state["scanner6_btc_display_window"] = {
                "start_candle_time": btc_candle_time,
                "direction": btc_data["direction"],
            }
    else:
        diagnostics[btc_reason] = diagnostics.get(btc_reason, 0) + 1

    window = state.get("scanner6_btc_display_window") or {}
    window_start = window.get("start_candle_time")
    window_direction = window.get("direction")
    elapsed_btc_candles: int | None = None
    if window_start is not None and window_direction in ("BUY", "SELL") and btc_latest_candle_time is not None:
        delta = int(btc_latest_candle_time) - int(window_start)
        if delta >= 0 and delta % INTERVAL_MS == 0:
            elapsed_btc_candles = delta // INTERVAL_MS

    LOG.info(
        "BTC_LEADER symbol=%s new_signal=%s active_direction=%s elapsed_closed_candles=%s reason=%s",
        btc_symbol, btc_signal["direction"] if btc_signal else None,
        window_direction, elapsed_btc_candles, btc_reason,
    )

    # Scan all altcoins independently; the display gate is applied only below.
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

    # The BTC signal report is sent at the trigger. Altcoin reports are enabled
    # only on the next two closed BTC candles, and only in the BTC signal direction.
    if btc_signal is not None:
        display_btc_signal = btc_signal
        display_signals: list[dict] = []
        display_direction = btc_signal["direction"]
        report_elapsed = None
        report_enabled = True
    elif window_direction in ("BUY", "SELL") and elapsed_btc_candles in (1, 2):
        # After the BTC trigger, report only during the next two closed candles.
        # Outside that window, suppress every report until a fresh BTC signal.
        display_btc_signal = None
        display_direction = str(window_direction)
        display_signals = [item for item in found if item["direction"] == display_direction]
        report_elapsed = int(elapsed_btc_candles)
        report_enabled = True
    else:
        display_btc_signal = None
        display_direction = None
        display_signals = []
        report_elapsed = None
        report_enabled = False

    report_ordered = ([display_btc_signal] if display_btc_signal is not None else []) + display_signals
    for item in report_ordered:
        seen[item["symbol"]] = int(item["candle_time"])

    messages = build_report_messages(
        display_btc_signal, btc_latest_two_colors,
        display_signals, display_direction, report_elapsed
    )
    diagnostics["signals"] = len(report_ordered)
    diagnostics["display_direction"] = display_direction or "unavailable"
    diagnostics["btc_window_elapsed"] = elapsed_btc_candles if elapsed_btc_candles is not None else "unavailable"
    diagnostics["hidden_outside_window"] = len(found) if elapsed_btc_candles not in (1, 2) or btc_signal is not None else 0
    LOG.info(
        "SCAN_DIAGNOSTICS btc_window_direction=%s workers=%s %s",
        window_direction,
        workers,
        " ".join(f"{key}={value}" for key, value in diagnostics.items()),
    )
    if report_enabled:
        if not report_ordered and elapsed_btc_candles in (1, 2) and btc_signal is None:
            messages.append(f"No confirmed {display_direction} altcoin signals in this BTC display window.")
        header = "Scanner 6 | Kraken Futures | 15m"
        send_telegram("\n".join([header] + messages))
    else:
        LOG.info("REPORT_SUPPRESSED: no BTC signal history available")
    save_state(state)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        LOG.exception("Scanner 6 failed")
        sys.exit(1)
