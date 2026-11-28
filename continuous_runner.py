#!/usr/bin/env python3
"""Continuous execution wrapper for the unchanged Scanner 7.1 engine."""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SCAN_INTERVAL_SECONDS = 120
SESSION_MINUTES = 350
SESSION_SECONDS = SESSION_MINUTES * 60
SCANNER_PATH = Path(__file__).resolve().with_name("scanner.py")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
)
LOG = logging.getLogger("scanner71-continuous-runner")


def run_session() -> int:
    if not SCANNER_PATH.is_file():
        LOG.error("Scanner engine not found: %s", SCANNER_PATH)
        return 2

    started_at = time.monotonic()
    deadline = started_at + SESSION_SECONDS
    cycle = 0
    child: subprocess.Popen | None = None

    def stop_child(signum, _frame):
        LOG.warning("Received signal %s; stopping the active scan cleanly", signum)
        if child is not None and child.poll() is None:
            child.terminate()

    previous_sigint = signal.signal(signal.SIGINT, stop_child)
    previous_sigterm = signal.signal(signal.SIGTERM, stop_child)
    try:
        while time.monotonic() < deadline:
            cycle += 1
            cycle_started = time.monotonic()
            elapsed = cycle_started - started_at
            LOG.info(
                "Starting Scanner 7.1 cycle %d (session elapsed %.1f min; target start interval %ds)",
                cycle, elapsed / 60.0, SCAN_INTERVAL_SECONDS,
            )
            try:
                child = subprocess.Popen([sys.executable, "-u", str(SCANNER_PATH)])
                return_code = child.wait()
                if return_code == 0:
                    LOG.info("Scanner 7.1 cycle %d completed successfully", cycle)
                else:
                    LOG.error("Scanner 7.1 cycle %d exited with code %d; continuing", cycle, return_code)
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
                LOG.exception("Scanner 7.1 cycle %d could not be completed; continuing", cycle)
            finally:
                child = None

            # Start-to-start cadence: schedule from the previous cycle's start.
            # If a scan itself takes >=120s, begin the next one immediately after
            # it exits; subprocess.wait() guarantees that cycles never overlap.
            next_start = cycle_started + SCAN_INTERVAL_SECONDS
            remaining = min(next_start, deadline) - time.monotonic()
            if remaining > 0:
                LOG.info("Waiting %.1f seconds before the next scan cycle", remaining)
                try:
                    time.sleep(remaining)
                except KeyboardInterrupt:
                    LOG.info("Stop requested during the inter-cycle wait")
                    return 130

        LOG.info(
            "Continuous session reached its %d-minute limit after %d scan cycles; exiting cleanly",
            SESSION_MINUTES, cycle,
        )
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        assert SCAN_INTERVAL_SECONDS == 120
        assert SESSION_MINUTES == 350
        assert SCANNER_PATH.name == "scanner.py"
        print("Continuous Runner self-tests: OK")
        raise SystemExit(0)
    raise SystemExit(run_session())
