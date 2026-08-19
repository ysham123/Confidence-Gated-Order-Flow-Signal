"""Feeds recorded (or live) frames through `OrderBook` and emits a Polars
DataFrame of point-in-time book events plus one of trades -- the boundary
where reconstruction's inherently-sequential state hands off to vectorized,
bulk processing.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import polars as pl

from book.order_book import (
    DEPTH_LEVELS_CAPTURED, BookEvent, ChecksumMismatch, OrderBook,
)
from feed.parsing import parse_frame

logger = logging.getLogger(__name__)


def iter_recorded_frames(paths: Iterable[Path]) -> Iterator[tuple[float, dict]]:
    """Yields (recv_ts, parsed_frame) across recorded files, in file order.
    Caller is responsible for passing paths already sorted by date.

    A file the recorder still has open lacks its gzip end-of-stream marker
    (only written on close), so reading it mid-write raises EOFError once
    the last flushed-but-unfinalized block is reached. That's expected, not
    corruption: stop cleanly and yield everything decoded up to that point.
    """
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        try:
            with opener(path, "rt") as f:
                for line in f:
                    if not line.strip():
                        continue
                    wrapper = json.loads(line)
                    yield wrapper["recv_ts"], parse_frame(wrapper["raw"])
        except EOFError:
            logger.info("%s: stopped at incomplete tail (file still being "
                        "written)", path)


class TradeEvent:
    __slots__ = ("recv_ts", "exch_ts", "symbol", "side", "price", "qty",
                 "trade_id")

    def __init__(self, recv_ts: float, d: dict) -> None:
        self.recv_ts = recv_ts
        self.exch_ts = d.get("timestamp")
        self.symbol = d["symbol"]
        self.side = d["side"]
        self.price = Decimal(str(d["price"]))
        self.qty = Decimal(str(d["qty"]))
        self.trade_id = d.get("trade_id")

    def as_dict(self) -> dict:
        return {
            "recv_ts": self.recv_ts, "exch_ts": self.exch_ts,
            "symbol": self.symbol, "side": self.side,
            "price": float(self.price), "qty": float(self.qty),
            "trade_id": self.trade_id,
        }


class Reconstructor:
    """One OrderBook per symbol; resyncs a symbol from scratch (discarding
    updates until the next snapshot) on any checksum mismatch rather than
    silently continuing on state that's provably wrong."""

    def __init__(self, symbols: list[str], depth: int) -> None:
        self.depth = depth
        self.books: dict[str, OrderBook] = {
            s: OrderBook(symbol=s, subscribed_depth=depth) for s in symbols
        }
        self.synced: dict[str, bool] = dict.fromkeys(symbols, False)
        self.book_events: list[BookEvent] = []
        self.trade_events: list[TradeEvent] = []
        self.checksum_mismatches = 0
        self.frames_seen = 0
        self.frames_skipped_unsynced = 0

    def feed(self, recv_ts: float, frame: dict) -> None:
        self.frames_seen += 1
        channel = frame.get("channel")
        if channel == "book":
            self._feed_book(recv_ts, frame)
        elif channel == "trade":
            self._feed_trade(recv_ts, frame)
        # heartbeat / status / subscriptions / error: nothing to reconstruct

    def _feed_book(self, recv_ts: float, frame: dict) -> None:
        msg_type = frame.get("type")
        for entry in frame.get("data", []):
            symbol = entry["symbol"]
            book = self.books.get(symbol)
            if book is None:
                continue
            if msg_type == "snapshot":
                self.book_events.append(book.apply_snapshot(entry, recv_ts))
                self.synced[symbol] = True
                continue
            if not self.synced.get(symbol):
                self.frames_skipped_unsynced += 1
                continue
            try:
                self.book_events.append(book.apply_update(entry, recv_ts))
            except ChecksumMismatch as exc:
                logger.warning("%s -- discarding book until next snapshot",
                                exc)
                self.checksum_mismatches += 1
                self.synced[symbol] = False

    def _feed_trade(self, recv_ts: float, frame: dict) -> None:
        for entry in frame.get("data", []):
            if entry.get("symbol") not in self.books:
                continue
            self.trade_events.append(TradeEvent(recv_ts, entry))

    def to_polars(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        depth_cols = [f"{side}_{field}_{i + 1}"
                      for side in ("bid", "ask")
                      for field in ("price", "qty")
                      for i in range(DEPTH_LEVELS_CAPTURED)]

        def _flatten_depth(vals: list) -> list[float | None]:
            return [float(v) if v is not None else None for v in vals]

        book_rows = []
        for e in self.book_events:
            row = asdict(e)
            for k in ("best_bid", "best_ask", "best_bid_qty", "best_ask_qty"):
                row[k] = float(row[k]) if row[k] is not None else None
            for side, field in (("bid", "prices"), ("bid", "qtys"),
                                 ("ask", "prices"), ("ask", "qtys")):
                col_field = "price" if field == "prices" else "qty"
                flat = _flatten_depth(row.pop(f"{side}_{field}"))
                for i, v in enumerate(flat):
                    row[f"{side}_{col_field}_{i + 1}"] = v
            book_rows.append(row)
        empty_schema = {
            "recv_ts": pl.Float64, "exch_ts": pl.Utf8, "symbol": pl.Utf8,
            "best_bid": pl.Float64, "best_ask": pl.Float64,
            "best_bid_qty": pl.Float64, "best_ask_qty": pl.Float64,
            "n_bid_levels": pl.Int64, "n_ask_levels": pl.Int64,
            "msg_type": pl.Utf8,
            **{c: pl.Float64 for c in depth_cols},
        }
        books_df = pl.DataFrame(book_rows) if book_rows else pl.DataFrame(
            schema=empty_schema)
        trades_df = pl.DataFrame([t.as_dict() for t in self.trade_events]) \
            if self.trade_events else pl.DataFrame(
            schema={"recv_ts": pl.Float64, "exch_ts": pl.Utf8,
                    "symbol": pl.Utf8, "side": pl.Utf8, "price": pl.Float64,
                    "qty": pl.Float64, "trade_id": pl.Int64})
        return books_df, trades_df


def reconstruct(paths: list[Path], symbols: list[str],
                 depth: int) -> Reconstructor:
    rec = Reconstructor(symbols, depth)
    for recv_ts, frame in iter_recorded_frames(sorted(paths)):
        rec.feed(recv_ts, frame)
    return rec
