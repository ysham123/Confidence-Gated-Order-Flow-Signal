from decimal import Decimal

import pytest

from book.order_book import ChecksumMismatch, OrderBook, compute_checksum

# Kraken's own published worked example for the book-v2 checksum algorithm:
# https://docs.kraken.com/exchange/guides/websockets/book-checksum-v2
KRAKEN_EXAMPLE_BIDS = [
    ("45283.5", "0.10000000"), ("45283.4", "1.54582015"),
    ("45282.1", "0.10000000"), ("45281.0", "0.10000000"),
    ("45280.3", "1.54592586"), ("45279.0", "0.07990000"),
    ("45277.6", "0.03310103"), ("45277.5", "0.30000000"),
    ("45277.3", "1.54602737"), ("45276.6", "0.15445238"),
]
KRAKEN_EXAMPLE_ASKS = [
    ("45285.2", "0.00100000"), ("45286.4", "1.54571953"),
    ("45286.6", "1.54571109"), ("45289.6", "1.54560911"),
    ("45290.2", "0.15890660"), ("45291.8", "1.54553491"),
    ("45294.7", "0.04454749"), ("45296.1", "0.35380000"),
    ("45297.5", "0.09945542"), ("45299.5", "0.18772827"),
]
KRAKEN_EXAMPLE_CHECKSUM = 3310070434


def _snapshot_payload(bids, asks, checksum=None):
    return {
        "bids": [{"price": p, "qty": q} for p, q in bids],
        "asks": [{"price": p, "qty": q} for p, q in asks],
        "checksum": checksum,
        "timestamp": "2024-01-01T00:00:00Z",
    }


def test_checksum_matches_kraken_worked_example():
    bids = {Decimal(p): Decimal(q) for p, q in KRAKEN_EXAMPLE_BIDS}
    asks = {Decimal(p): Decimal(q) for p, q in KRAKEN_EXAMPLE_ASKS}
    assert compute_checksum(bids, asks) == KRAKEN_EXAMPLE_CHECKSUM


def test_apply_snapshot_accepts_matching_checksum():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=25)
    payload = _snapshot_payload(KRAKEN_EXAMPLE_BIDS, KRAKEN_EXAMPLE_ASKS,
                                 checksum=KRAKEN_EXAMPLE_CHECKSUM)
    event = book.apply_snapshot(payload, recv_ts=0.0)
    assert event.best_bid == Decimal("45283.5")
    assert event.best_ask == Decimal("45285.2")
    assert not book.is_crossed()


def test_apply_snapshot_rejects_wrong_checksum():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=25)
    payload = _snapshot_payload(KRAKEN_EXAMPLE_BIDS, KRAKEN_EXAMPLE_ASKS,
                                 checksum=KRAKEN_EXAMPLE_CHECKSUM + 1)
    with pytest.raises(ChecksumMismatch):
        book.apply_snapshot(payload, recv_ts=0.0)
    assert book.checksum_failures == 1


def test_update_removes_level_on_zero_qty():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=25)
    book.apply_snapshot(
        _snapshot_payload(KRAKEN_EXAMPLE_BIDS, KRAKEN_EXAMPLE_ASKS), 0.0)
    update = {
        "bids": [{"price": "45283.5", "qty": "0"}],
        "asks": [],
        "checksum": None,
        "timestamp": "2024-01-01T00:00:01Z",
    }
    event = book.apply_update(update, recv_ts=1.0)
    assert Decimal("45283.5") not in book.bids
    assert event.best_bid == Decimal("45283.4")  # next-best bid now on top


def test_update_replaces_existing_level_qty():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=25)
    book.apply_snapshot(
        _snapshot_payload(KRAKEN_EXAMPLE_BIDS, KRAKEN_EXAMPLE_ASKS), 0.0)
    update = {
        "bids": [{"price": "45283.5", "qty": "9.0"}],
        "asks": [],
        "checksum": None,
        "timestamp": "2024-01-01T00:00:01Z",
    }
    book.apply_update(update, recv_ts=1.0)
    assert book.bids[Decimal("45283.5")] == Decimal("9.0")


def test_book_never_crosses_after_valid_updates():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=25)
    book.apply_snapshot(
        _snapshot_payload(KRAKEN_EXAMPLE_BIDS, KRAKEN_EXAMPLE_ASKS), 0.0)
    # Tighten the bid right up to (but not through) the best ask.
    update = {
        "bids": [{"price": "45285.1", "qty": "1.0"}],
        "asks": [],
        "checksum": None,
        "timestamp": "2024-01-01T00:00:01Z",
    }
    book.apply_update(update, recv_ts=1.0)
    assert not book.is_crossed()
    assert book.best_bid()[0] == Decimal("45285.1")


def test_truncation_keeps_only_subscribed_depth():
    book = OrderBook(symbol="BTC/USD", subscribed_depth=3)
    snapshot = _snapshot_payload(
        [("100", "1"), ("99", "1"), ("98", "1")],
        [("101", "1"), ("102", "1"), ("103", "1")],
    )
    book.apply_snapshot(snapshot, recv_ts=0.0)
    # A new best bid pushes the book to 4 levels; depth=3 means the worst
    # (98) must be silently dropped even though no qty:0 arrives for it.
    update = {
        "bids": [{"price": "100.5", "qty": "1"}],
        "asks": [],
        "checksum": None,
        "timestamp": "2024-01-01T00:00:01Z",
    }
    book.apply_update(update, recv_ts=1.0)
    assert len(book.bids) == 3
    assert Decimal("98") not in book.bids
    assert Decimal("100.5") in book.bids


def test_format_component_handles_all_zero_quantity():
    from book.order_book import _format_component
    assert _format_component(Decimal("0.00000000")) == "0"
