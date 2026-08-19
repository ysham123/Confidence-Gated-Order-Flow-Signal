"""Computes one feature vector "live" from a small rolling buffer of recent
grid rows, reusing the exact same `features.signals.build_features` code
the training pipeline uses (not a second, hand-optimized reimplementation
that could silently drift from what the model was trained on) -- correctness
over speed here; the buffer is deliberately small (just long enough to
cover the longest lookback window) so re-running the batch feature function
on it is still cheap enough to benchmark honestly as a "live" cost.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from features.signals import build_features


def latest_feature_row(state_buffer: pl.DataFrame, trades_buffer: pl.DataFrame,
                        grid_ms: int, windows_steps: dict[str, int]
                        ) -> pl.DataFrame:
    """`state_buffer`/`trades_buffer`: the most recent rows for ONE symbol,
    at least `max(windows_steps) + 1` of them, oldest first. Returns the
    single most-recent row of computed features (a 1-row DataFrame)."""
    features = build_features(state_buffer, trades_buffer, grid_ms,
                               windows_steps)
    return features.tail(1)


def to_model_input(feature_row: pl.DataFrame, feat_names: list[str],
                    symbol: str) -> np.ndarray:
    """Assembles a model input row matching `feat_names` (the exact,
    ordered column list saved at training time by
    `features_matrix.build_xy`) exactly -- values are looked up by name,
    not by positional assumption, so this can't silently drift out of sync
    with whatever order training happened to produce."""
    row = feature_row.to_dicts()[0]
    values = []
    for name in feat_names:
        if name.startswith("symbol_"):
            values.append(1.0 if name == f"symbol_{symbol}" else 0.0)
        else:
            values.append(float(row[name]))
    return np.asarray(values, dtype=np.float32)
