"""L2 order book reconstruction for Kraken's `book` v2 channel.

State is a plain dict-of-Decimal, not a Polars structure: this is an
inherently sequential, incremental process (each update depends on the exact
prior state), which is what a plain stateful object is for. Polars enters
once reconstruction has produced a stream of point-in-time records (see
`replay.py`) and downstream processing becomes bulk/vectorized.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from decimal import Decimal


class ChecksumMismatch(Exception):
    """Local book state disagrees with the exchange's own CRC32 of it."""


def _format_component(value: Decimal) -> str:
    # Kraken's checksum recipe: drop the decimal point, then leading zeros,
    # keeping at least one digit. Verified byte-for-byte against Kraken's
    # published worked example (checksum 3310070434) before this shipped.
    s = format(value, "f").replace(".", "").lstrip("0")
    return s if s else "0"


def compute_checksum(bids: dict[Decimal, Decimal],
                      asks: dict[Decimal, Decimal]) -> int:
    """CRC32 over the top-10 asks (low->high) then top-10 bids (high->low),
    per Kraken's documented book-v2 checksum algorithm."""
    top_asks = sorted(asks.items())[:10]
    top_bids = sorted(bids.items(), reverse=True)[:10]
    parts = [
        _format_component(price) + _format_component(qty)
        for price, qty in top_asks
    ]
    parts += [
        _format_component(price) + _format_component(qty)
        for price, qty in top_bids
    ]
    return zlib.crc32("".join(parts).encode("ascii")) & 0xFFFFFFFF


DEPTH_LEVELS_CAPTURED = 5  # top-N levels flattened into BookEvent, each side


@dataclass
class BookEvent:
    """One point-in-time observation of book state, emitted after each
    applied message. Flat top-N-level fields (not full depth) so this
    converts straight into a Polars DataFrame with a fixed schema; the full
    book stays in the OrderBook object for anything that needs more."""

    recv_ts: float
    exch_ts: str | None
    symbol: str
    best_bid: Decimal | None
    best_ask: Decimal | None
    best_bid_qty: Decimal | None
    best_ask_qty: Decimal | None
    n_bid_levels: int
    n_ask_levels: int
    msg_type: str  # "snapshot" | "update"
    # Flattened top-N depth, level 1 = best. Missing levels are None.
    bid_prices: list[Decimal | None] = field(default_factory=list)
    bid_qtys: list[Decimal | None] = field(default_factory=list)
    ask_prices: list[Decimal | None] = field(default_factory=list)
    ask_qtys: list[Decimal | None] = field(default_factory=list)


@dataclass
class OrderBook:
    """Single-symbol L2 book: full price -> qty maps, not depth-truncated,
    so downstream feature code can look as deep as it wants regardless of
    the feed's subscribed `depth`."""

    symbol: str
    subscribed_depth: int
    bids: dict[Decimal, Decimal] = field(default_factory=dict)
    asks: dict[Decimal, Decimal] = field(default_factory=dict)
    updates_applied: int = 0
    checksum_failures: int = 0

    def apply_snapshot(self, data: dict, recv_ts: float) -> BookEvent:
        self.bids = {Decimal(lv["price"]): Decimal(lv["qty"])
                     for lv in data["bids"]}
        self.asks = {Decimal(lv["price"]): Decimal(lv["qty"])
                     for lv in data["asks"]}
        self._verify(data.get("checksum"))
        self.updates_applied += 1
        return self._event(recv_ts, data.get("timestamp"), "snapshot")

    def apply_update(self, data: dict, recv_ts: float) -> BookEvent:
        for lv in data.get("bids", []):
            self._apply_level(self.bids, lv)
        for lv in data.get("asks", []):
            self._apply_level(self.asks, lv)
        # Kraken only guarantees the top `subscribed_depth` levels are kept
        # current; levels pushed out of that window arrive silently (no
        # qty:0), so the book must self-truncate after every update.
        self._truncate(self.bids, reverse=True)
        self._truncate(self.asks, reverse=False)
        self._verify(data.get("checksum"))
        self.updates_applied += 1
        return self._event(recv_ts, data.get("timestamp"), "update")

    @staticmethod
    def _apply_level(side: dict[Decimal, Decimal], lv: dict) -> None:
        price, qty = Decimal(lv["price"]), Decimal(lv["qty"])
        if qty == 0:
            side.pop(price, None)
        else:
            side[price] = qty

    def _truncate(self, side: dict[Decimal, Decimal], reverse: bool) -> None:
        if len(side) <= self.subscribed_depth:
            return
        keep = dict(sorted(side.items(), reverse=reverse)[
            :self.subscribed_depth])
        side.clear()
        side.update(keep)

    def _verify(self, expected: int | None) -> None:
        if expected is None:
            return
        actual = compute_checksum(self.bids, self.asks)
        if actual != expected:
            self.checksum_failures += 1
            raise ChecksumMismatch(
                f"{self.symbol}: local checksum {actual} != feed checksum "
                f"{expected} after {self.updates_applied} updates")

    def best_bid(self) -> tuple[Decimal, Decimal] | None:
        return max(self.bids.items()) if self.bids else None

    def best_ask(self) -> tuple[Decimal, Decimal] | None:
        return min(self.asks.items()) if self.asks else None

    def is_crossed(self) -> bool:
        bb, ba = self.best_bid(), self.best_ask()
        return bb is not None and ba is not None and bb[0] >= ba[0]

    def depth(self, n: int, side: str) -> list[tuple[Decimal, Decimal]]:
        book = self.bids if side == "bid" else self.asks
        return sorted(book.items(), reverse=(side == "bid"))[:n]

    def _event(self, recv_ts: float, exch_ts: str | None,
               msg_type: str) -> BookEvent:
        bb, ba = self.best_bid(), self.best_ask()
        bid_levels = self.depth(DEPTH_LEVELS_CAPTURED, "bid")
        ask_levels = self.depth(DEPTH_LEVELS_CAPTURED, "ask")
        pad = DEPTH_LEVELS_CAPTURED
        return BookEvent(
            recv_ts=recv_ts, exch_ts=exch_ts, symbol=self.symbol,
            best_bid=bb[0] if bb else None,
            best_ask=ba[0] if ba else None,
            best_bid_qty=bb[1] if bb else None,
            best_ask_qty=ba[1] if ba else None,
            n_bid_levels=len(self.bids), n_ask_levels=len(self.asks),
            msg_type=msg_type,
            bid_prices=[p for p, _ in bid_levels] + [None] * (
                pad - len(bid_levels)),
            bid_qtys=[q for _, q in bid_levels] + [None] * (
                pad - len(bid_levels)),
            ask_prices=[p for p, _ in ask_levels] + [None] * (
                pad - len(ask_levels)),
            ask_qtys=[q for _, q in ask_levels] + [None] * (
                pad - len(ask_levels)),
        )
