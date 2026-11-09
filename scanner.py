#!/usr/bin/env python3
"""Scanner 7 - Kraken Futures, 15m SQZMOM histogram only.

BTC is checked on every execution (the GitHub Actions workflow should run every
5 minutes). A fresh BTC signal starts a three-report altcoin window: immediately,
then 15 minutes later, then 15 minutes after that. Only same-direction altcoin
signals are reported. All calculations use closed 15-minute candles.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

BASE = "https://futures.kraken.com"
CHARTS = f"{BASE}/api/charts/v1"
INSTRUMENTS_URL = f"{BASE}/derivatives/api/v3/instruments"
TICKERS_URL = f"{BASE}/derivatives/api/v3/tickers"

TIMEFRAME = "15m"
INTERVAL_MS = 15 * 60 * 1000
REPORT_INTERVAL_MS = 15 * 60 * 1000
CANDLE_LIMIT = 500
MAX_CANDLE_AGE_MS = INTERVAL_MS
STATE_PATH = Path(os.getenv("STATE_PATH", "state.json"))
STATE_KEY = "scanner7"

# Exact histogram inputs from the supplied LazyBear Pine source.
# `val` uses lengthKC=20. BB/KC multipliers and TrueRange only affect the
# squeeze-state dots, not the histogram value or its four histogram colors.
SQZ_KC_LENGTH = 20

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner7")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Scanner7/1.0", "Accept": "application/json"})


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
        raise RuntimeError("Kraken returned no tradable futures instruments.")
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
    candidates = [s for s in symbols if "XBT" in s and s.startswith(("PF_", "PI_", "FI_", "FF_"))]
    if not candidates:
        candidates = [s for s in symbols if "BTC" in s]
    if not candidates:
        raise RuntimeError("Could not identify a tradable BTC futures contract on Kraken.")
    return sorted(candidates)[0]


def fetch_candles(symbol: str) -> list[Candle]:
    url = f"{CHARTS}/trade/{symbol}/{TIMEFRAME}"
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


def sma(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    running = 0.0
    for i, value in enumerate(values):
        running += float(value)
        if i >= length:
            running -= float(values[i - length])
        if i >= length - 1:
            out[i] = running / length
    return out


def rolling_high(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        out[i] = max(values[i - length + 1:i + 1])
    return out


def rolling_low(values: list[float], length: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    for i in range(length - 1, len(values)):
        out[i] = min(values[i - length + 1:i + 1])
    return out


def linreg_endpoint(values: list[float | None], length: int) -> list[float | None]:
    """ta.linreg(source, length, 0): least-squares value at the window end."""
    out: list[float | None] = [None] * len(values)
    x_mean = (length - 1) / 2.0
    denominator = sum((x - x_mean) ** 2 for x in range(length))
    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]
        if any(v is None for v in window):
            continue
        y_mean = sum(float(v) for v in window) / length
        slope = sum((x - x_mean) * (float(window[x]) - y_mean) for x in range(length)) / denominator
        out[i] = y_mean + slope * (length - 1 - x_mean)
    return out


def sqzmom_histogram(candles: list[Candle]) -> list[float | None]:
    """Reproduce LazyBear's `val` histogram calculation from the supplied Pine.

    val = linreg(close - avg(avg(highest(high, lengthKC),
                                 lowest(low, lengthKC)),
                             sma(close, lengthKC)), lengthKC, 0)

    Only the histogram is needed by Scanner 7. BB/KC squeeze-state settings
    do not enter this `val` expression and therefore do not affect its colors.
    """
    highs = [c.high for c in candles]
    lows = [c.low for c in candles]
    closes = [c.close for c in candles]
    highest = rolling_high(highs, SQZ_KC_LENGTH)
    lowest = rolling_low(lows, SQZ_KC_LENGTH)
    close_sma = sma(closes, SQZ_KC_LENGTH)

    source: list[float | None] = [None] * len(candles)
    for i in range(len(candles)):
        if highest[i] is None or lowest[i] is None or close_sma[i] is None:
            continue
        highest_lowest_avg = (float(highest[i]) + float(lowest[i])) / 2.0
        inner_avg = (highest_lowest_avg + float(close_sma[i])) / 2.0
        source[i] = closes[i] - inner_avg
    return linreg_endpoint(source, SQZ_KC_LENGTH)


def histogram_color(value: float, previous: float) -> str:
    """Exact supplied Pine `bcolor` mapping; previous `na` is Pine `nz` = 0."""
    if value > 0.0:
        return "LIGHT_GREEN" if value > previous else "DARK_GREEN"  # lime / green
    return "LIGHT_RED" if value < previous else "DARK_RED"  # red / maroon


def last_three_colors(histogram: list[float | None]) -> list[str] | None:
    if len(histogram) < 3:
        return None
    recent = histogram[-3:]
    if any(value is None for value in recent):
        return None
    # Each color depends on the preceding histogram value, so include the
    # value immediately before the three bars as well.
    if len(histogram) < 4 or histogram[-4] is None:
        return None
    values = [float(v) for v in histogram[-4:]]
    return [histogram_color(values[i], values[i - 1]) for i in range(1, 4)]


SELL_PATTERNS = {
    ("LIGHT_GREEN", "DARK_GREEN", "DARK_GREEN"),
    ("DARK_RED", "LIGHT_RED", "LIGHT_RED"),
}
BUY_PATTERNS = {
    ("LIGHT_RED", "DARK_RED", "DARK_RED"),
    ("DARK_GREEN", "LIGHT_GREEN", "LIGHT_GREEN"),
}


def detect_signal(candles: list[Candle]) -> tuple[str | None, list[str] | None]:
    if len(candles) < 4:
        return None, None
    histogram = sqzmom_histogram(candles)
    colors = last_three_colors(histogram)
    if colors is None:
        return None, None
    pattern = tuple(colors)
    if pattern in BUY_PATTERNS:
        return "BUY", colors
    if pattern in SELL_PATTERNS:
        return "SELL", colors
    return None, colors


def ticker_change_24h(ticker: dict | None) -> float | None:
    if not ticker:
        return None
    try:
        value = ticker.get("change24h")
        if value is not None:
            return float(value)
        last, open24 = ticker.get("last"), ticker.get("open24h")
        if last is not None and open24 not in (None, 0):
            return (float(last) / float(open24) - 1.0) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def change_1h(candles: list[Candle]) -> float | None:
    """Last closed 15m close versus the close four 15m candles earlier."""
    if len(candles) < 5:
        return None
    reference, latest = candles[-5].close, candles[-1].close
    if reference == 0:
        return None
    return (latest / reference - 1.0) * 100.0


def analyze_market(symbol: str) -> tuple[str, dict[str, Any]]:
    try:
        candles = fetch_candles(symbol)
        if len(candles) < 60:
            return symbol, {"reason": "insufficient_history", "candle_count": len(candles)}
        if candle_is_stale(candles[-1]):
            return symbol, {"reason": "stale_candles", "candle_time": candles[-1].time}
        direction, colors = detect_signal(candles)
        if direction is None:
            return symbol, {"reason": "no_signal", "last_three_colors": colors,
                            "latest_closed_candle_time": candles[-1].time}
        return symbol, {
            "reason": "signal",
            "direction": direction,
            "colors": colors,
            "candle_time": candles[-1].time,
            "change1h": change_1h(candles),
        }
    except Exception as exc:
        LOG.warning("Market %s skipped: %s", symbol, exc)
        return symbol, {"reason": "fetch_or_analysis_error", "error": str(exc)}


def load_state() -> dict:
    if not STATE_PATH.exists():
        return {"schema_version": 7, STATE_KEY: {
            "last_btc_signal_candle": None,
            "active_cycle": None,
            "last_reported_alt_candles": {},
        }}
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise RuntimeError("state.json must contain a JSON object")
    data = state.setdefault(STATE_KEY, {})
    data.setdefault("last_btc_signal_candle", None)
    data.setdefault("active_cycle", None)
    data.setdefault("last_reported_alt_candles", {})
    state["schema_version"] = 7
    return state


def save_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f}%"


def signal_line(item: dict, prefix: str = "") -> str:
    dot = "🟢" if item["direction"] == "BUY" else "🔴"
    return (f"{prefix}{dot} {item['symbol']} | {item['direction']} | "
            f"24h: {fmt_pct(item.get('change24h'))} | 1h: {fmt_pct(item.get('change1h'))}")


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOG.warning("Telegram secrets are not set; report will only appear in Actions log.")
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
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram rejected message: {data}")


def build_report(btc_item: dict | None, alt_items: list[dict], report_number: int) -> str:
    lines = [f"Scanner 7 | Kraken Futures | 15m | SQZMOM | Report {report_number}/3"]
    if btc_item is not None:
        lines.append(signal_line(btc_item, prefix="BTC: "))
    # All same-direction altcoin signals are ranked by highest 24h percentage
    # gain, regardless of BUY/SELL direction. BTC is always shown first.
    ordered = sorted(
        alt_items,
        key=lambda item: (item.get("change24h") is None,
                          -(item.get("change24h") if item.get("change24h") is not None else 0.0)),
    )
    if ordered:
        lines.extend(signal_line(item) for item in ordered)
    else:
        lines.append("No matching altcoin signals.")
    return "\n".join(lines)


def scan_altcoins(symbols: list[str], btc_symbol: str, direction: str,
                  tickers: dict[str, dict], last_reported: dict[str, int]) -> tuple[list[dict], dict[str, int]]:
    found: list[dict] = []
    workers = max(2, min(16, int(os.getenv("SCAN_WORKERS", "10"))))
    alt_symbols = [symbol for symbol in symbols if symbol != btc_symbol]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(analyze_market, symbol): symbol for symbol in alt_symbols}
        for future in as_completed(futures):
            symbol, data = future.result()
            if data.get("reason") != "signal" or data.get("direction") != direction:
                continue
            candle_time = int(data["candle_time"])
            if last_reported.get(symbol) == candle_time:
                continue
            item = {
                "symbol": symbol,
                **data,
                "change24h": ticker_change_24h(tickers.get(symbol)),
            }
            found.append(item)
            last_reported[symbol] = candle_time
    return found, last_reported


def run() -> int:
    now_ms = int(time.time() * 1000)
    state = load_state()
    scanner_state = state[STATE_KEY]

    # BTC is always fetched and evaluated on every workflow execution.
    instruments = get_instruments()
    tickers = get_tickers()
    symbols = sorted({str(item.get("symbol", "")).upper()
                      for item in instruments if item.get("symbol")})
    btc_symbol = pick_btc_symbol(instruments)
    btc_name, btc_data = analyze_market(btc_symbol)
    if btc_name != btc_symbol:
        raise RuntimeError("BTC analysis returned an unexpected symbol")

    fresh_btc_signal: dict | None = None
    last_btc_candle = scanner_state.get("last_btc_signal_candle")
    if btc_data.get("reason") == "signal":
        btc_candle_time = int(btc_data["candle_time"])
        if last_btc_candle != btc_candle_time:
            fresh_btc_signal = {
                "symbol": btc_symbol,
                **btc_data,
                "change24h": ticker_change_24h(tickers.get(btc_symbol)),
            }
            scanner_state["last_btc_signal_candle"] = btc_candle_time
            scanner_state["active_cycle"] = {
                "direction": btc_data["direction"],
                "signal_candle_time": btc_candle_time,
                "started_at_ms": now_ms,
                "next_report_at_ms": now_ms,
                "reports_sent": 0,
            }
            LOG.info("NEW_BTC_SIGNAL direction=%s candle_time=%s colors=%s",
                     btc_data["direction"], btc_candle_time, btc_data.get("colors"))
    else:
        LOG.info("BTC_CHECK symbol=%s reason=%s colors=%s latest_closed=%s",
                 btc_symbol, btc_data.get("reason"), btc_data.get("last_three_colors"),
                 btc_data.get("latest_closed_candle_time"))

    cycle = scanner_state.get("active_cycle")
    report_due = False
    if isinstance(cycle, dict):
        due_at = int(cycle.get("next_report_at_ms", now_ms + 1))
        report_due = now_ms >= due_at

    if report_due and isinstance(cycle, dict):
        direction = str(cycle.get("direction", ""))
        report_number = int(cycle.get("reports_sent", 0)) + 1
        if direction not in ("BUY", "SELL") or report_number > 3:
            scanner_state["active_cycle"] = None
        else:
            last_reported = scanner_state.setdefault("last_reported_alt_candles", {})
            alt_items, last_reported = scan_altcoins(
                symbols, btc_symbol, direction, tickers, last_reported
            )
            scanner_state["last_reported_alt_candles"] = last_reported
            # BTC is displayed first only in the initial trigger report.
            message = build_report(fresh_btc_signal if report_number == 1 else None,
                                   alt_items, report_number)
            send_telegram(message)
            LOG.info("REPORT_SENT number=%s direction=%s alt_signals=%s",
                     report_number, direction, len(alt_items))
            cycle["reports_sent"] = report_number
            if report_number >= 3:
                scanner_state["active_cycle"] = None
                LOG.info("BTC_REPORT_CYCLE_COMPLETE; waiting for a fresh BTC signal")
            else:
                # Anchor the next report 15 minutes after this actual report,
                # avoiding back-to-back catch-up reports if a workflow run is late.
                cycle["next_report_at_ms"] = now_ms + REPORT_INTERVAL_MS
                scanner_state["active_cycle"] = cycle
    else:
        if isinstance(cycle, dict):
            LOG.info("BTC_CYCLE_ACTIVE direction=%s reports_sent=%s next_report_at_ms=%s; no altcoin scan until due",
                     cycle.get("direction"), cycle.get("reports_sent"), cycle.get("next_report_at_ms"))
        else:
            LOG.info("NO_ACTIVE_BTC_SIGNAL; BTC polling continues, altcoin scan/report suppressed")

    save_state(state)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception:
        LOG.exception("Scanner 7 failed")
        sys.exit(1)
