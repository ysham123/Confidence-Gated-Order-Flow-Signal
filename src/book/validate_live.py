"""Runs the live reconstruction for a short window and checks it two ways:

1. Independent cross-check: periodically pull a fresh snapshot from Kraken's
   *REST* Depth endpoint (a separate code path from the WS feed entirely) and
   compare its best bid/ask to what the locally reconstructed book says at
   that same moment.
2. Invariant check: every applied update is checked for a crossed book
   (best_bid >= best_ask) and every checksum failure is counted.

    python -m book.validate_live --symbols BTC/USD ETH/USD --seconds 60

Prints a short validation report at the end and exits non-zero if anything
looks wrong, so it can double as a CI-style smoke check.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import urllib.request
import json
from decimal import Decimal

from book.order_book import ChecksumMismatch
from book.replay import Reconstructor
from feed.kraken_client import KrakenBookClient

logger = logging.getLogger(__name__)

# WS friendly name -> REST altname, since Kraken's REST and WS APIs use
# different symbol spellings for the same pair (WS: "BTC/USD", REST: "XBTUSD").
REST_ALTNAME = {
    "BTC/USD": "XBTUSD", "ETH/USD": "ETHUSD", "SOL/USD": "SOLUSD",
}


def fetch_rest_top_of_book(ws_symbol: str) -> tuple[Decimal, Decimal] | None:
    altname = REST_ALTNAME.get(ws_symbol)
    if altname is None:
        return None
    url = f"https://api.kraken.com/0/public/Depth?pair={altname}&count=1"
    with urllib.request.urlopen(url, timeout=5) as resp:
        payload = json.loads(resp.read())
    if payload.get("error"):
        logger.warning("REST depth error for %s: %s", ws_symbol,
                        payload["error"])
        return None
    (result_key, book), = payload["result"].items()
    best_bid = Decimal(book["bids"][0][0])
    best_ask = Decimal(book["asks"][0][0])
    return best_bid, best_ask


async def run(symbols: list[str], depth: int, seconds: float,
               rest_check_interval: float) -> dict:
    client = KrakenBookClient(symbols=symbols, depth=depth,
                               include_trades=True)
    rec = Reconstructor(symbols, depth)
    crossed_events = 0
    rest_checks = []
    start = time.monotonic()
    last_rest_check = 0.0

    async for msg in client.messages():
        rec.feed(msg.recv_ts, msg.data)
        for symbol, book in rec.books.items():
            if rec.synced.get(symbol) and book.is_crossed():
                crossed_events += 1
                logger.error("CROSSED BOOK detected for %s", symbol)

        elapsed = time.monotonic() - start
        if elapsed - last_rest_check >= rest_check_interval:
            last_rest_check = elapsed
            for symbol in symbols:
                book = rec.books[symbol]
                if not rec.synced.get(symbol):
                    continue
                local_bb = book.best_bid()
                local_ba = book.best_ask()
                try:
                    rest = fetch_rest_top_of_book(symbol)
                except Exception as exc:  # network hiccup shouldn't kill the run
                    logger.warning("REST check failed for %s: %s", symbol,
                                   exc)
                    continue
                if rest is None or local_bb is None or local_ba is None:
                    continue
                rest_bid, rest_ask = rest
                match = local_bb[0] == rest_bid and local_ba[0] == rest_ask
                rest_checks.append({
                    "symbol": symbol, "t": elapsed,
                    "local_bid": float(local_bb[0]),
                    "local_ask": float(local_ba[0]),
                    "rest_bid": float(rest_bid), "rest_ask": float(rest_ask),
                    "match": match,
                })
                logger.info(
                    "[%.0fs] %s local=%s/%s rest=%s/%s %s",
                    elapsed, symbol, local_bb[0], local_ba[0], rest_bid,
                    rest_ask, "MATCH" if match else "DIFFER")

        if elapsed >= seconds:
            break

    return {
        "frames_seen": rec.frames_seen,
        "book_events": len(rec.book_events),
        "trade_events": len(rec.trade_events),
        "checksum_mismatches": rec.checksum_mismatches,
        "crossed_book_events": crossed_events,
        "frames_skipped_unsynced": rec.frames_skipped_unsynced,
        "rest_checks": rest_checks,
        "rest_check_matches": sum(1 for c in rest_checks if c["match"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTC/USD", "ETH/USD"])
    ap.add_argument("--depth", type=int, default=25)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--rest-check-interval", type=float, default=10.0)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    report = asyncio.run(run(args.symbols, args.depth, args.seconds,
                              args.rest_check_interval))

    print("\n=== validation report ===")
    for k, v in report.items():
        if k != "rest_checks":
            print(f"{k}: {v}")

    n_rest = len(report["rest_checks"])
    rest_match_rate = report["rest_check_matches"] / n_rest if n_rest else 0.0
    print(f"rest_check_match_rate: {rest_match_rate:.0%}")

    # The checksum is an exact, protocol-guaranteed check applied to every
    # single message; a REST mismatch is expected noise from comparing two
    # independently-polled sources a network round-trip apart during a fast
    # price move, so it's reported but not a hard gate. Zero tolerance is
    # only for what should be exactly zero regardless of timing: checksum
    # failures and crossed books.
    ok = (report["checksum_mismatches"] == 0
          and report["crossed_book_events"] == 0
          and n_rest > 0
          and rest_match_rate >= 0.5)
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
