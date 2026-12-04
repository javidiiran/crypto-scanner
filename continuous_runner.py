#!/usr/bin/env python3
"""Continuous execution wrapper for the unchanged Scanner 7.95 engine."""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

SCAN_INTERVAL_SECONDS = 120
# Keep the session below GitHub Actions' 360-minute job limit.
SESSION_MINUTES = 350
SESSION_SECONDS = SESSION_MINUTES * 60
SCANNER_PATH = Path(__file__).resolve().with_name("scanner.py")
CONTROL_PATH = Path(os.getenv("SCAN_CONTROL_PATH", Path(__file__).resolve().with_name("scan_control.json")))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner795-continuous-runner")


class TelegramScanControl:
    """Telegram START/STOP controls the scan loop, never the active scan child."""

    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = str(chat_id)
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.enabled = self._load_state()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.offset = 0
        self.thread: threading.Thread | None = None

    def _load_state(self) -> bool:
        try:
            data = json.loads(CONTROL_PATH.read_text(encoding="utf-8"))
            return bool(data.get("scan_enabled", True))
        except FileNotFoundError:
            return True
        except Exception:
            LOG.exception("Could not read scan-control state; defaulting to enabled")
            return True

    def _save_state(self) -> None:
        CONTROL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = CONTROL_PATH.with_suffix(CONTROL_PATH.suffix + ".tmp")
        with self.lock:
            temporary.write_text(
                json.dumps({"scan_enabled": self.enabled}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(CONTROL_PATH)

    def _api(self, method: str, payload: dict, timeout: int = 20) -> dict:
        response = requests.post(
            f"{self.base_url}/{method}", json=payload, timeout=timeout
        )
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {result}")
        return result

    def send_panel(self) -> None:
        status = "ENABLED" if self.enabled else "STOPPED"
        self._api("sendMessage", {
            "chat_id": self.chat_id,
            "text": f"Crypto Scanner 7.95 control panel — scan status: {status}",
            "reply_markup": {
                "inline_keyboard": [[
                    {"text": "▶ START SCAN", "callback_data": "scanner795_start"},
                    {"text": "■ STOP SCAN", "callback_data": "scanner795_stop"},
                ]]
            },
        })
        LOG.info("Telegram START/STOP control panel sent (status=%s)", status)

    def start(self) -> None:
        try:
            self.send_panel()
        except Exception:
            LOG.exception("Could not send Telegram scan-control panel")
        self.thread = threading.Thread(
            target=self._poll, name="telegram-scan-control", daemon=True
        )
        self.thread.start()

    def _poll(self) -> None:
        while not self.stop_event.is_set():
            try:
                result = self._api("getUpdates", {
                    "offset": self.offset,
                    "timeout": 10,
                    "allowed_updates": ["callback_query"],
                }, timeout=15)
                for update in result.get("result", []):
                    self.offset = max(self.offset, int(update.get("update_id", 0)) + 1)
                    self._handle_update(update)
            except Exception:
                LOG.exception("Telegram control polling failed; retrying")
                self.stop_event.wait(5)

    def _handle_update(self, update: dict) -> None:
        callback = update.get("callback_query") or {}
        message = callback.get("message") or {}
        chat = message.get("chat") or {}
        if str(chat.get("id", "")) != self.chat_id:
            return

        action = callback.get("data")
        if action == "scanner795_stop":
            self.enabled = False
            self._save_state()
            LOG.warning("STOP SCAN received; current cycle will finish before pausing")
            answer = "Scan paused after the current cycle finishes."
        elif action == "scanner795_start":
            self.enabled = True
            self._save_state()
            LOG.info("START SCAN received; scanning is enabled")
            answer = "Scanning enabled. The next cycle will start."
        else:
            return

        callback_id = callback.get("id")
        if callback_id:
            try:
                self._api("answerCallbackQuery", {
                    "callback_query_id": callback_id,
                    "text": answer,
                })
            except Exception:
                LOG.exception("Could not acknowledge Telegram button press")

    def wait_until_enabled(self, deadline: float) -> bool:
        while not self.stop_event.is_set() and time.monotonic() < deadline:
            if self.enabled:
                return True
            LOG.info("Scanner 7.95 is PAUSED; waiting for Telegram START SCAN")
            self.stop_event.wait(min(5, max(0.1, deadline - time.monotonic())))
        return self.enabled and time.monotonic() < deadline

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)


def run_session() -> int:
    if not SCANNER_PATH.is_file():
        LOG.error("Scanner engine not found: %s", SCANNER_PATH)
        return 2

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    control = TelegramScanControl(token, chat_id) if token and chat_id else None
    if control:
        control.start()
    else:
        LOG.warning("Telegram scan controls disabled: TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID missing")

    started_at = time.monotonic()
    deadline = started_at + SESSION_SECONDS
    cycle = 0
    child: subprocess.Popen | None = None

    def stop_child(signum, _frame):
        LOG.warning("Received OS signal %s; stopping active child cleanly", signum)
        if child is not None and child.poll() is None:
            child.terminate()

    previous_sigint = signal.signal(signal.SIGINT, stop_child)
    previous_sigterm = signal.signal(signal.SIGTERM, stop_child)
    try:
        while time.monotonic() < deadline:
            if control and not control.wait_until_enabled(deadline):
                break

            cycle += 1
            cycle_started = time.monotonic()
            elapsed = cycle_started - started_at
            LOG.info(
                "Starting Scanner 7.95 cycle %d (session elapsed %.1f min; target start interval %ds)",
                cycle, elapsed / 60.0, SCAN_INTERVAL_SECONDS,
            )
            try:
                child = subprocess.Popen([sys.executable, "-u", str(SCANNER_PATH)])
                return_code = child.wait()
                if return_code == 0:
                    LOG.info("Scanner 7.95 cycle %d completed successfully", cycle)
                else:
                    LOG.error("Scanner 7.95 cycle %d exited with code %d; continuing", cycle, return_code)
            except KeyboardInterrupt:
                LOG.info("Stop requested by keyboard; ending continuous session")
                if child is not None and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                return 130
            except Exception:
                LOG.exception("Scanner 7.95 cycle %d could not be completed; continuing", cycle)
            finally:
                child = None

            # STOP is deliberately honored only after this child has exited,
            # so the current cycle and its normal Telegram report can finish.
            if control and not control.enabled:
                LOG.info("STOP SCAN active: current cycle finished; no further cycles until START")
                continue

            next_start = cycle_started + SCAN_INTERVAL_SECONDS
            while time.monotonic() < min(next_start, deadline):
                if control and not control.enabled:
                    break
                time.sleep(min(1.0, max(0.05, min(next_start, deadline) - time.monotonic())))

        LOG.info(
            "Continuous session ended after %d scan cycles (session limit or paused state)",
            cycle,
        )
        return 0
    finally:
        if control:
            control.close()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        assert SCAN_INTERVAL_SECONDS == 120
        assert SESSION_MINUTES == 350
        assert SCANNER_PATH.name == "scanner.py"
        assert CONTROL_PATH.name == "scan_control.json"
        print("Scanner 7.95 Continuous Runner self-tests: OK")
        raise SystemExit(0)
    raise SystemExit(run_session())
