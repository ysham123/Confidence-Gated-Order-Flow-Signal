"""Forward-looking targets -- the one place in this package `.shift()` is
allowed to look into the future (negative shift). Kept in its own module so
`signals.py` can be mechanically checked (grep for `shift(-`) to contain
none of this.
"""

from __future__ import annotations

import polars as pl


def add_targets(df: pl.DataFrame, horizons_ms: dict[str, int], grid_ms: int
                 ) -> pl.DataFrame:
    """For each horizon, adds `target_ret_<h>` (forward mid-price return)
    and `target_up_<h>` (1 if that return is positive, 0 if negative, null
    if exactly zero -- see below). The last `n` rows of each symbol also get
    a null target (no future data exists yet); both null cases must be
    dropped before training, not imputed.

    A literal zero return isn't a "down" outcome: at 100ms grid spacing the
    best quote frequently doesn't move at all between consecutive samples,
    so folding "flat" into class 0 (as a naive `ret > 0` would) buries the
    genuine up/down signal under a dominant flat-labeled-as-down majority
    and makes plain accuracy meaningless. Excluding flat rows keeps
    `target_up` a real direction label; `target_ret` still carries the
    magnitude (including zeros) for anything that wants it, e.g. backtest
    PnL, where a flat period correctly contributes ~0 regardless of
    prediction.
    """
    exprs = []
    for name, horizon_ms in horizons_ms.items():
        if horizon_ms % grid_ms != 0:
            raise ValueError(
                f"horizon {horizon_ms}ms must be a multiple of grid_ms "
                f"({grid_ms}ms)")
        n = horizon_ms // grid_ms
        future_mid = pl.col("mid").shift(-n).over("symbol")
        ret = (future_mid - pl.col("mid")) / pl.col("mid")
        target_up = (
            pl.when(ret > 0).then(1)
            .when(ret < 0).then(0)
            .otherwise(None)
            .cast(pl.Int8)
        )
        exprs.append(ret.alias(f"target_ret_{name}"))
        exprs.append(target_up.alias(f"target_up_{name}"))
    return df.with_columns(exprs)
