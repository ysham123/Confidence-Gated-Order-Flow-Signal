"""Feature computation on the uniform grid produced by `grid.py`. Every
function here only reads the current row and rows strictly *before* it:
`.diff()`, `.rolling_*()`, and `.shift()` with a positive argument (which
pulls a value from `n` rows *earlier*, i.e. the past). Shifting by a
negative argument pulls from the future and is reserved for `target.py`.
`tests/test_no_leakage.py` enforces this by checking that truncating the
future never changes a feature's past value.

Windows are expressed in grid steps (an integer count of `grid_ms`-spaced
rows), computed by the caller from wall-clock windows via `grid.py`'s
GRID_MS_DEFAULT, so every "500ms window" claim is exact, not approximate.
"""

from __future__ import annotations

import polars as pl

SYM = pl.col("symbol")


def add_mid_price(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        ((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid"),
    )


def add_spread(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        (pl.col("best_ask") - pl.col("best_bid")).alias("spread"),
        ((pl.col("best_ask") - pl.col("best_bid")) / pl.col("mid") * 1e4)
        .alias("spread_bps"),
    )


def add_queue_imbalance(df: pl.DataFrame) -> pl.DataFrame:
    """(bid - ask) / (bid + ask) queue size, at best level and summed over
    the captured top-5 depth. +1 = all resting size is on the bid."""
    bid5 = sum(pl.col(f"bid_qty_{i}").fill_null(0.0) for i in range(1, 6))
    ask5 = sum(pl.col(f"ask_qty_{i}").fill_null(0.0) for i in range(1, 6))
    return df.with_columns(
        ((pl.col("best_bid_qty") - pl.col("best_ask_qty"))
         / (pl.col("best_bid_qty") + pl.col("best_ask_qty")))
        .alias("queue_imbalance_l1"),
        ((bid5 - ask5) / (bid5 + ask5)).alias("queue_imbalance_l5"),
    )


def add_depth_change(df: pl.DataFrame, windows: dict[str, int]
                      ) -> pl.DataFrame:
    """Change in best-level queue size over each window (grid steps)."""
    exprs = []
    for name, n in windows.items():
        exprs.append(
            (pl.col("best_bid_qty") - pl.col("best_bid_qty").shift(n))
            .over("symbol").alias(f"bid_qty_chg_{name}")
        )
        exprs.append(
            (pl.col("best_ask_qty") - pl.col("best_ask_qty").shift(n))
            .over("symbol").alias(f"ask_qty_chg_{name}")
        )
    return df.with_columns(exprs)


def add_order_flow_imbalance(df: pl.DataFrame, windows: dict[str, int]
                              ) -> pl.DataFrame:
    """Cont/Kukanov/Stoikov-style order flow imbalance, discretized to the
    grid: for each window, compare best-quote (price, size) now vs `n`
    grid steps ago and classify the transition. Positive = net buy
    pressure (bid strengthened and/or ask weakened).

        bid_contrib = qty_now                 if price rose   (new, higher level)
                    = qty_now - qty_before     if price flat   (size changed in place)
                    = -qty_before              if price fell   (old level pulled/emptied)
    ask_contrib mirrors this with the inequality flipped (price *falling*
    is the "new, more aggressive" case for asks). ofi = bid_contrib - ask_contrib.

    This is the classical per-event OFI formula applied once per window
    (state-then vs state-now) rather than summed over every individual
    order-book event inside the window -- a coarser, disclosed
    simplification that's far simpler to get right on a resampled grid.
    """
    exprs = []
    for name, n in windows.items():
        prev_bp = pl.col("best_bid").shift(n).over("symbol")
        prev_bq = pl.col("best_bid_qty").shift(n).over("symbol")
        prev_ap = pl.col("best_ask").shift(n).over("symbol")
        prev_aq = pl.col("best_ask_qty").shift(n).over("symbol")

        bid_contrib = (
            pl.when(pl.col("best_bid") > prev_bp).then(pl.col("best_bid_qty"))
            .when(pl.col("best_bid") == prev_bp)
            .then(pl.col("best_bid_qty") - prev_bq)
            .otherwise(-prev_bq)
        )
        ask_contrib = (
            pl.when(pl.col("best_ask") < prev_ap).then(pl.col("best_ask_qty"))
            .when(pl.col("best_ask") == prev_ap)
            .then(pl.col("best_ask_qty") - prev_aq)
            .otherwise(-prev_aq)
        )
        exprs.append((bid_contrib - ask_contrib).alias(f"ofi_{name}"))
    return df.with_columns(exprs)


def add_realized_vol(df: pl.DataFrame, windows: dict[str, int]
                      ) -> pl.DataFrame:
    """sqrt(sum of squared one-grid-step log returns) over the window --
    a standard discretized realized-volatility estimator."""
    logret = (pl.col("mid").log() - pl.col("mid").shift(1).log()).over(
        "symbol").alias("_logret")
    df = df.with_columns(logret)
    exprs = []
    for name, n in windows.items():
        exprs.append(
            (pl.col("_logret") ** 2).rolling_sum(window_size=n).over(
                "symbol").sqrt().alias(f"realized_vol_{name}")
        )
    return df.with_columns(exprs).drop("_logret")


def add_momentum(df: pl.DataFrame, windows: dict[str, int]) -> pl.DataFrame:
    """Simple return of mid price over the window (grid steps back)."""
    exprs = []
    for name, n in windows.items():
        prev = pl.col("mid").shift(n).over("symbol")
        exprs.append(((pl.col("mid") - prev) / prev).alias(
            f"momentum_{name}"))
    return df.with_columns(exprs)


def add_trade_intensity(df: pl.DataFrame, windows: dict[str, int],
                         grid_ms: int) -> pl.DataFrame:
    """Rolling trade arrival rate (trades/sec) and net signed volume over
    each window, from the already-bucketed per-grid-step trade columns."""
    exprs = []
    step_s = grid_ms / 1000.0
    for name, n in windows.items():
        window_s = n * step_s
        exprs.append(
            (pl.col("trade_count").rolling_sum(window_size=n)
             .over("symbol") / window_s).alias(f"trade_rate_{name}")
        )
        exprs.append(
            pl.col("trade_signed_volume").rolling_sum(window_size=n)
            .over("symbol").alias(f"trade_signed_volume_{name}")
        )
    return df.with_columns(exprs)


DEFAULT_WINDOWS_STEPS = {
    "100ms": 1, "500ms": 5, "1s": 10, "5s": 50,
}  # in grid steps at GRID_MS_DEFAULT=100; caller rescales if grid_ms differs


def build_features(grid_state: pl.DataFrame, grid_trades: pl.DataFrame,
                    grid_ms: int, windows_steps: dict[str, int] | None = None
                    ) -> pl.DataFrame:
    windows_steps = windows_steps or DEFAULT_WINDOWS_STEPS
    df = grid_state.join(grid_trades, on=["symbol", "grid_ts"], how="inner")
    df = df.sort(["symbol", "grid_ts"])
    df = add_mid_price(df)
    df = add_spread(df)
    df = add_queue_imbalance(df)
    df = add_depth_change(df, windows_steps)
    df = add_order_flow_imbalance(df, windows_steps)
    df = add_realized_vol(df, windows_steps)
    df = add_momentum(df, windows_steps)
    df = add_trade_intensity(df, windows_steps, grid_ms)
    return df
