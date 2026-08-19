"""Turns the feature DataFrame from `features.pipeline` into an (X, y)
matrix for a specific horizon.

Excluded from X, and why:
  - identifiers/time (`symbol` handled separately, `grid_ts`, `recv_ts`):
    absolute values, not signal -- a timestamp or symbol string isn't
    something a model should key off of directly (`symbol` still enters
    the model, just one-hot encoded below, not as a raw identifier).
  - absolute price levels (`best_bid`, `best_ask`, `mid`, `bid_price_i`,
    `ask_price_i`): including a raw price would let a tree memorize price
    ranges instead of learning microstructure dynamics, and silently stops
    generalizing the moment price drifts outside the training range.
  - every `target_*` column except the one being predicted: these are
    forward-looking by construction (see features/target.py) and must
    never appear in X regardless of which horizon's model is being built.

Known limitation, disclosed rather than silently accepted: remaining
quantity-based features (OFI, depth qty, trade volume) are in each asset's
native units, not USD-notional-normalized, so their scale differs across
symbols (e.g. a "1 unit" order book move means very different things for
BTC vs SOL). Pooling symbols into one model with this un-normalized scale
is a real approximation; the one-hot symbol feature lets a tree-based model
partially compensate by conditioning splits on it, which a linear model
could not do.
"""

from __future__ import annotations

import numpy as np
import polars as pl

EXCLUDED_ALWAYS = {
    "symbol", "grid_ts", "recv_ts",
    "best_bid", "best_ask", "mid",
    *(f"bid_price_{i}" for i in range(1, 6)),
    *(f"ask_price_{i}" for i in range(1, 6)),
}


def feature_columns(df: pl.DataFrame) -> list[str]:
    return sorted(
        c for c in df.columns
        if c not in EXCLUDED_ALWAYS and not c.startswith("target_")
    )


def build_xy(df: pl.DataFrame, horizon_name: str, symbols: list[str]
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Returns (X, y, target_ret, feature_names). Drops rows with any null
    feature or a null target for this horizon (window warmup at the start
    of a symbol's series, missing forward data at the end, or a flat
    zero-return row with no directional label -- see features/target.py)."""
    target_up_col = f"target_up_{horizon_name}"
    target_ret_col = f"target_ret_{horizon_name}"
    feat_cols = feature_columns(df)

    clean = df.select(["symbol", *feat_cols, target_up_col, target_ret_col])
    clean = clean.drop_nulls(subset=[*feat_cols, target_up_col])

    symbol_dummies = clean.select("symbol").to_dummies(columns=["symbol"])
    # Every symbol gets its own column regardless of what this split
    # happens to contain, so train/val/test share an identical feature
    # space even if one split is missing a symbol.
    for s in symbols:
        col = f"symbol_{s}"
        if col not in symbol_dummies.columns:
            symbol_dummies = symbol_dummies.with_columns(
                pl.lit(0, dtype=pl.UInt8).alias(col))
    symbol_cols = sorted(f"symbol_{s}" for s in symbols)
    symbol_dummies = symbol_dummies.select(symbol_cols)

    X = np.hstack([
        clean.select(feat_cols).to_numpy(),
        symbol_dummies.to_numpy(),
    ]).astype(np.float64)
    y = clean[target_up_col].to_numpy().astype(np.int64)
    target_ret = clean[target_ret_col].to_numpy().astype(np.float64)
    return X, y, target_ret, [*feat_cols, *symbol_cols]
