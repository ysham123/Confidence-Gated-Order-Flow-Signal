"""Strict chronological train/val/test split.

The cut is made on wall-clock time, globally across all symbols pooled
together -- not per-symbol row counts. A row-count split could put symbol A's
9:00-9:05 data in "train" while symbol B's 9:00-9:05 data lands in "test",
which leaks market-wide conditions at a given instant across the boundary
even though no single symbol's own rows were shuffled. Cutting by a shared
time boundary is the only way "no shuffling across the time boundary" holds
simultaneously for every symbol.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass
class SplitBounds:
    train_end: float
    val_end: float


def compute_split_bounds(df: pl.DataFrame, train_frac: float = 0.6,
                          val_frac: float = 0.2) -> SplitBounds:
    t0, t1 = df["grid_ts"].min(), df["grid_ts"].max()
    span = t1 - t0
    return SplitBounds(
        train_end=t0 + span * train_frac,
        val_end=t0 + span * (train_frac + val_frac),
    )


def apply_split(df: pl.DataFrame, bounds: SplitBounds
                 ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    train = df.filter(pl.col("grid_ts") < bounds.train_end)
    val = df.filter((pl.col("grid_ts") >= bounds.train_end)
                     & (pl.col("grid_ts") < bounds.val_end))
    test = df.filter(pl.col("grid_ts") >= bounds.val_end)
    return train, val, test
