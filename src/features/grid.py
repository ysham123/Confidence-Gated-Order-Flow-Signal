"""Resamples irregular book/trade events onto a uniform time grid, per
symbol. Everything downstream (features, rolling windows, forward targets)
operates on this grid rather than on raw event timestamps: it's what makes
a fixed forward horizon ("mid-price change 500ms ahead") a well-defined,
row-shift operation instead of a variable-lag lookup.

Grid timestamps are aligned to epoch-relative multiples of `grid_ms`
(`floor(t / step) * step`), not to each symbol's first observed timestamp --
that's what lets the trade-bucket grid (naturally epoch-aligned, since a
bucket is "trades with floor(recv_ts/step) == bucket") line up with the
book-state grid via an exact join instead of a second as-of join.
"""

from __future__ import annotations

import polars as pl

GRID_MS_DEFAULT = 100  # matches the shortest target horizon (100ms)


def _bucket_start(ts_expr: pl.Expr, grid_ms: int) -> pl.Expr:
    step = grid_ms / 1000.0
    return (ts_expr / step).floor() * step


def build_grid(books_df: pl.DataFrame, grid_ms: int = GRID_MS_DEFAULT
                ) -> pl.DataFrame:
    """One row per symbol per `grid_ms`-spaced timestamp, spanning that
    symbol's own recorded range (symbols need not share a start/end)."""
    step = grid_ms / 1000.0
    frames = []
    for symbol in books_df["symbol"].unique().to_list():
        sub = books_df.filter(pl.col("symbol") == symbol)
        t0, t1 = sub["recv_ts"].min(), sub["recv_ts"].max()
        start = (t0 // step) * step
        n_steps = int((t1 - start) // step) + 1
        grid_ts = [round(start + i * step, 6) for i in range(n_steps)]
        frames.append(pl.DataFrame({
            "symbol": [symbol] * n_steps,
            "grid_ts": grid_ts,
        }))
    return pl.concat(frames).sort(["symbol", "grid_ts"])


def asof_join_book_state(grid: pl.DataFrame, books_df: pl.DataFrame
                          ) -> pl.DataFrame:
    """Attaches, at every grid timestamp, the most recently applied book
    state *at or before* that timestamp (`strategy="backward"`) -- the
    as-of join is what guarantees a grid row only ever sees the past."""
    state_cols = [c for c in books_df.columns
                  if c not in ("recv_ts", "exch_ts", "symbol", "msg_type")]
    out = []
    for symbol in grid["symbol"].unique().to_list():
        g = grid.filter(pl.col("symbol") == symbol).sort("grid_ts")
        b = (books_df.filter(pl.col("symbol") == symbol)
             .sort("recv_ts")
             .select(["recv_ts", *state_cols]))
        joined = g.join_asof(b, left_on="grid_ts", right_on="recv_ts",
                              strategy="backward")
        out.append(joined)
    return pl.concat(out).sort(["symbol", "grid_ts"])


def bucket_trades(grid: pl.DataFrame, trades_df: pl.DataFrame,
                   grid_ms: int = GRID_MS_DEFAULT) -> pl.DataFrame:
    """Per-grid-bucket trade count/volume/signed-volume, exact-joined onto
    the grid: a bucket [grid_ts, grid_ts + grid_ms) only ever aggregates
    trades that happened inside it, so this can never look ahead."""
    base = grid.select(["symbol", "grid_ts"])
    if trades_df.is_empty():
        return base.with_columns(
            pl.lit(0, dtype=pl.UInt32).alias("trade_count"),
            pl.lit(0.0).alias("trade_volume"),
            pl.lit(0.0).alias("trade_signed_volume"),
        )
    signed_qty = pl.when(pl.col("side") == "buy").then(
        pl.col("qty")).otherwise(-pl.col("qty"))
    bucketed = (
        trades_df
        .with_columns(signed_qty.alias("signed_qty"))
        .with_columns(_bucket_start(pl.col("recv_ts"), grid_ms).round(6)
                      .alias("grid_ts"))
        .group_by(["symbol", "grid_ts"])
        .agg(
            pl.len().alias("trade_count"),
            pl.col("qty").sum().alias("trade_volume"),
            pl.col("signed_qty").sum().alias("trade_signed_volume"),
        )
    )
    return (
        base.join(bucketed, on=["symbol", "grid_ts"], how="left")
        .with_columns(
            pl.col("trade_count").fill_null(0),
            pl.col("trade_volume").fill_null(0.0),
            pl.col("trade_signed_volume").fill_null(0.0),
        )
    )
