#!/usr/bin/env python3
"""Independent TradingView symbol/Technical Ratings discovery for Scanner 7.95.

Run beside scanner.py: python tradingview_ratings_resolver.py --scanner scanner.py
Writes tradingview_symbols.json atomically. Does not modify the scanner or state.json.
"""
from __future__ import annotations
import argparse, importlib.util, json, logging, os, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path

LOG = logging.getLogger("tv_resolver")


def load_scanner(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Scanner module not found: {path}")
    spec = importlib.util.spec_from_file_location("scanner795_for_tv_resolver", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load scanner module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try: os.unlink(temp_name)
        except OSError: pass
        raise


def main():
    parser = argparse.ArgumentParser(description="Discover TradingView aliases and All Technical Ratings for every Kraken Futures asset")
    parser.add_argument("--scanner", default="scanner.py", help="Path to the unchanged Scanner 7.95 module")
    parser.add_argument("--output", default="tradingview_symbols.json")
    args = parser.parse_args()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    sc = load_scanner(Path(args.scanner).resolve())
    out = Path(args.output).resolve()
    old = {}
    if out.exists():
        try: old = json.loads(out.read_text(encoding="utf-8"))
        except Exception as exc: LOG.warning("Existing resolver file unreadable; rebuilding: %s", exc)
    instruments = sc.get_instruments()
    # Keep every Kraken contract, while grouping duplicate contracts by base-asset query set.
    rows = {str(x.get("symbol", "")).upper(): x for x in instruments if x.get("symbol")}
    contracts = sorted(rows)
    records = {}
    for symbol in contracts:
        queries = sc._tv_search_queries(symbol, rows[symbol])
        previous = (old.get("assets") or {}).get(symbol, {})
        records[symbol] = {
            "kraken_symbol": symbol,
            "asset_queries": queries,
            "native_ticker": sc._tv_ticker_for_future(symbol),
            "candidate_tickers": list(previous.get("candidate_tickers", [])),
            "selected_ticker": None,
            "ratings_all": {},
            "status": "pending",
        }

    # Search all aliases for all contracts, not only those that failed native lookup.
    candidates = set()
    search_cache = {}
    for symbol in contracts:
        rec = records[symbol]
        native = rec.get("native_ticker")
        if native: candidates.add(native)
        for query in rec["asset_queries"]:
            if query not in search_cache:
                search_cache[query] = sc._tv_symbol_search(query)
                time.sleep(0.08)  # be polite to public symbol-search endpoint
            rec["candidate_tickers"].extend(search_cache[query])
        rec["candidate_tickers"] = list(dict.fromkeys(([native] if native else []) + rec["candidate_tickers"]))
        candidates.update(rec["candidate_tickers"])

    LOG.info("Discovered %d unique TradingView candidates for %d Kraken Futures contracts", len(candidates), len(contracts))
    ratings_by_ticker = sc._scan_tv_ratings(sorted(candidates))

    # Choose only candidates that return actual All ratings; preserve the full candidate list.
    for symbol in contracts:
        rec = records[symbol]
        valid = [(ticker, ratings_by_ticker[ticker]) for ticker in rec["candidate_tickers"] if ticker in ratings_by_ticker]
        if valid:
            # Native Kraken Futures match wins when it has data; otherwise use resolver's ranked order.
            native = rec.get("native_ticker")
            selected = next(((t, r) for t, r in valid if t == native), valid[0])
            rec["selected_ticker"] = selected[0]
            rec["ratings_all"] = selected[1]
            rec["all_valid_candidates"] = [{"ticker": t, "ratings_all": r} for t, r in valid]
            rec["status"] = "resolved"
        else:
            rec["status"] = "unresolved"
            rec["all_valid_candidates"] = []

    resolved_count = sum(r.get("status") == "resolved" for r in records.values())
    payload = {
        "schema_version": 1,
        "source": "Kraken Futures instruments + TradingView symbol search + TradingView Technical Ratings All",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframes": list(sc.TV_INTERVAL_COLUMNS.keys()),
        "counts": {"kraken_contracts": len(contracts), "resolved": resolved_count, "unresolved": len(contracts)-resolved_count},
        "assets": records,
    }
    atomic_json(out, payload)
    LOG.info("Saved %s | resolved=%d unresolved=%d", out, resolved_count, len(contracts)-resolved_count)
    for symbol, rec in records.items():
        if rec.get("status") != "resolved": LOG.warning("UNRESOLVED %s queries=%s candidates=%d", symbol, rec.get("asset_queries"), len(rec.get("candidate_tickers", [])))
    print(json.dumps(payload["counts"], ensure_ascii=False))

if __name__ == "__main__":
    main()
