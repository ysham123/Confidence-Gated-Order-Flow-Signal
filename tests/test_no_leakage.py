"""Proves features never see the future and targets always do.

The test: compute features/targets on the full series, then recompute on a
truncated prefix (rows after some cutoff deleted) and compare the rows that
exist in both runs. A feature is leakage-free iff truncating the future
never changes its past values. A target is *supposed* to change under
truncation (its whole job is to look forward), so the same harness is used
to assert the opposite for targets -- if it didn't, the harness itself
would be too weak to catch anything.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from features.signals import build_features
from features.target import add_targets

N_ROWS = 60
GRID_MS = 100
SYMBOL = "TEST/USD"


def _synthetic_state(n: int) -> pl.DataFrame:
    """Deterministic, mildly noisy random-walk book state -- enough
    structure (price moves, qty moves, occasional level-count changes) to
    exercise every feature's branches, but reproducible across runs."""
    prices = [100.0]
    for i in range(1, n):
        prices.append(prices[-1] + math.sin(i / 3.0) * 0.05
                       + (0.01 if i % 7 == 0 else -0.005))
    rows = []
    for i in range(n):
        mid = prices[i]
        spread = 0.02 + 0.005 * (i % 3)
        bb, ba = round(mid - spread / 2, 4), round(mid + spread / 2, 4)
        rows.append({
            "symbol": SYMBOL,
            "grid_ts": i * (GRID_MS / 1000.0),
            "best_bid": bb, "best_ask": ba,
            "best_bid_qty": 1.0 + (i % 5) * 0.3,
            "best_ask_qty": 1.2 + (i % 4) * 0.2,
            "n_bid_levels": 25, "n_ask_levels": 25,
            **{f"bid_price_{k}": round(bb - k * 0.01, 4) for k in range(1, 6)},
            **{f"bid_qty_{k}": 1.0 + k * 0.1 + (i % 3) for k in range(1, 6)},
            **{f"ask_price_{k}": round(ba + k * 0.01, 4) for k in range(1, 6)},
            **{f"ask_qty_{k}": 1.0 + k * 0.1 + (i % 4) for k in range(1, 6)},
        })
    return pl.DataFrame(rows)


def _synthetic_trades(n: int) -> pl.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "symbol": SYMBOL, "grid_ts": i * (GRID_MS / 1000.0),
            "trade_count": i % 3,
            "trade_volume": (i % 3) * 0.5,
            "trade_signed_volume": ((i % 5) - 2) * 0.3,
        })
    return pl.DataFrame(rows)


def _feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("target_")]


@pytest.fixture
def full_features() -> pl.DataFrame:
    state = _synthetic_state(N_ROWS)
    trades = _synthetic_trades(N_ROWS)
    return build_features(state, trades, GRID_MS)


CUTOFF = 40  # keep rows [0, CUTOFF) when truncating


def test_features_are_invariant_to_truncating_the_future(full_features):
    state = _synthetic_state(N_ROWS).filter(pl.col("grid_ts") <
                                             CUTOFF * GRID_MS / 1000.0)
    trades = _synthetic_trades(N_ROWS).filter(pl.col("grid_ts") <
                                               CUTOFF * GRID_MS / 1000.0)
    truncated = build_features(state, trades, GRID_MS)

    cols = _feature_columns(full_features)
    full_prefix = full_features.head(CUTOFF).select(cols)
    truncated = truncated.select(cols)

    assert full_prefix.height == truncated.height
    for col in cols:
        full_vals = full_prefix[col].to_list()
        trunc_vals = truncated[col].to_list()
        for i, (a, b) in enumerate(zip(full_vals, trunc_vals)):
            a_nan = a is None or (isinstance(a, float) and math.isnan(a))
            b_nan = b is None or (isinstance(b, float) and math.isnan(b))
            if a_nan and b_nan:
                continue
            assert a == pytest.approx(b, rel=1e-9, abs=1e-12), (
                f"leakage in {col!r} at row {i}: full={a} truncated={b} "
                f"-- this feature's value changed when future rows were "
                f"deleted, meaning it depends on data that shouldn't "
                f"exist yet")


def test_targets_do_change_when_the_future_is_truncated():
    """Sanity check on the harness itself: if this failed, the truncation
    test above would be too weak to prove anything (it would pass even for
    a genuinely leaky feature, simply because nothing in the test setup
    is sensitive to the future)."""
    state = _synthetic_state(N_ROWS)
    horizons = {"500ms": 500}

    full = add_targets(
        build_features(state, _synthetic_trades(N_ROWS), GRID_MS),
        horizons, GRID_MS)

    truncated_state = state.filter(
        pl.col("grid_ts") < CUTOFF * GRID_MS / 1000.0)
    truncated_trades = _synthetic_trades(N_ROWS).filter(
        pl.col("grid_ts") < CUTOFF * GRID_MS / 1000.0)
    truncated = add_targets(
        build_features(truncated_state, truncated_trades, GRID_MS),
        horizons, GRID_MS)

    # Rows near the truncation boundary lose their forward-looking target
    # (it becomes null) purely because the future they'd reference was
    # deleted -- that IS the forward-looking dependency working correctly.
    full_tail = full.head(CUTOFF)["target_ret_500ms"].to_list()
    trunc_tail = truncated["target_ret_500ms"].to_list()
    became_null = sum(
        1 for a, b in zip(full_tail, trunc_tail)
        if a is not None and b is None)
    assert became_null > 0, (
        "expected some near-boundary targets to become null after "
        "truncating the future; got none, which means this test isn't "
        "actually exercising forward-looking behavior")


def test_no_feature_uses_negative_shift():
    """Mechanical guard: `signals.py` must never call `.shift()` with a
    negative argument -- that's reserved for `target.py`. Cheap to check
    directly against the source rather than only inferring it indirectly
    through data."""
    import inspect

    import features.signals as signals_module

    source = inspect.getsource(signals_module)
    assert "shift(-" not in source, (
        "found a negative .shift() in features/signals.py -- forward "
        "shifts belong only in features/target.py")
