# Scanner 7.97 — Kraken Futures

Independent Kraken Futures scanner. The signal engine runs from closed Kraken candles; Technical Ratings are calculated locally by the scanner and do not call TradingView.

## Signal pipeline

- 5m closed-candle SQZMOM creates the initial direction.
- The same symbol must pass 15m SQZMOM color confirmation; unconfirmed events wait in an independent 30-minute basket.
- ADX 5m/15m, 30m Impulse MACD position, 15m exhaustion, and the independent 1h RSI-fatigue wait are applied as configured in `scanner.py`.
- The final independent 60-minute basket waits for matching closed 5m and 1m Impulse MACD line positions.
- Native Technical Ratings use the TradingView TechnicalRating v3 indicator set, calculated from Kraken OHLCV candles. A final signal is reported only when that signal symbol's own Overall ratings on 5m, 15m, and 30m all match its direction. BTC Technical Ratings are report-only and do not block signals. No TradingView API, symbol search, resolver, or symbol database is used.
- BTC does not globally authorize or block other symbols; its 30m Impulse MACD is used only for report ordering.
- Report numbering uses Asia/Tehran.

## Telegram scan controls

At runner startup, the bot sends a separate control-panel message with:

- **▶ START SCAN** — enables scanning; the next scan cycle starts.
- **■ STOP SCAN** — lets the active scan cycle finish (including its normal report delivery), then pauses all future scan cycles.

A STOP remains in effect indefinitely, including across GitHub Actions session restarts, until START is pressed. The runner persists this setting in `scan_control.json`; the workflow commits it alongside `state.json`.

Telegram control uses Bot API `getUpdates` polling. The bot must not have a webhook configured, and no other process may poll `getUpdates` using the same bot token at the same time. Only callbacks from the configured `TELEGRAM_CHAT_ID` are accepted.

## Files required

- `scanner.py` — scanner engine and built-in self-tests.
- `continuous_runner.py` — non-overlapping scan loop (120-second target cadence; 350-minute session) and Telegram START/STOP controls.
- `.github/workflows/scanner797-continuous.yml` — GitHub Actions runner, state/control persistence, and session continuation.
- `requirements.txt` — Python dependencies.

Do not remove these files independently; the workflow depends on the runner, the runner depends on `scanner.py`, and the scanner requires the listed Python packages.

## GitHub Actions setup

Add these repository Actions secrets if Telegram delivery is required:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Run **Actions → Scanner 7.97 Continuous Runner → Run workflow** to start a session. The workflow persists `state.json` and `scan_control.json` between sessions.

## Local setup and checks

```bash
python -m pip install -r requirements.txt
python scanner.py --self-test
python continuous_runner.py --self-test
python continuous_runner.py
```

The self-tests are local logic checks. A live Kraken scan and Telegram delivery still require network access and valid credentials.
