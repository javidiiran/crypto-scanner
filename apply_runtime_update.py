#!/usr/bin/env python3
"""Apply the Scanner 10.3 runtime-only update to scanner.py."""
from pathlib import Path
import sys

path = Path("scanner.py")
if not path.is_file():
    sys.exit("ERROR: scanner.py not found in the current directory.")

source = path.read_text(encoding="utf-8")
start_marker = "# GitHub-hosted runners have a hard six-hour job limit."
end_marker = 'if __name__=="__main__":'
start = source.find(start_marker)
end = source.find(end_marker, start if start >= 0 else 0)
if start < 0 or end < 0:
    sys.exit("ERROR: expected Scanner 10.3 runtime section was not found; no changes made.")

replacement = """# GitHub-hosted runners have a hard six-hour job limit.
# The workflow is scheduled every six hours. End this session after 330 minutes,
# leaving a 30-minute safety window for runner shutdown and scheduling variance.
MAX_RUN_SECONDS = 330 * 60


def run():
    \"\"\"Continuously scan every 120 seconds, then exit cleanly before job timeout.\"\"\"
    session_started = time.monotonic()
    cycle = 0
    LOG.info(
        "Scanner 10.3: continuous session started (%ds cadence; %.1fh max)",
        SCAN_INTERVAL_SECONDS,
        MAX_RUN_SECONDS / 3600,
    )

    while True:
        elapsed_session = time.monotonic() - session_started
        remaining = MAX_RUN_SECONDS - elapsed_session
        if remaining <= 0:
            break

        cycle += 1
        cycle_started = time.monotonic()
        LOG.info("Scanner 10.3: beginning continuous scan cycle %d", cycle)

        try:
            run_once()
        except KeyboardInterrupt:
            LOG.info("Scanner 10.3 stopped by user")
            raise
        except Exception:
            # Temporary/API errors do not terminate the continuous session.
            LOG.exception("Scanner 10.3 scan cycle %d failed; continuing", cycle)

        cycle_elapsed = time.monotonic() - cycle_started
        remaining = MAX_RUN_SECONDS - (time.monotonic() - session_started)
        if remaining <= 0:
            break

        # Preserve the configured 120-second start-to-start cadence.
        delay = min(max(1.0, SCAN_INTERVAL_SECONDS - cycle_elapsed), remaining)
        LOG.info(
            "Scanner 10.3: cycle %d finished in %.1fs; next scan in %.1fs",
            cycle,
            cycle_elapsed,
            delay,
        )
        time.sleep(delay)

    LOG.info(
        "Scanner 10.3: continuous session completed after %d cycles; exiting cleanly",
        cycle,
    )


"""
updated = source[:start] + replacement + source[end:]
path.write_text(updated, encoding="utf-8")
print("OK: scanner.py runtime section updated.")
print("Signal logic, indicators, state schema, charts and Telegram code are untouched.")
print("Replace the repository workflow with scan.yml from this package.")
