"""End-to-end: recorded frames -> reconstructed book/trade events -> grid ->
features -> targets -> one feature-ready Polars DataFrame.

    python -m features.pipeline --raw-dir data/raw --out data/features.parquet
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import polars as pl

from book.replay import reconstruct
from features.grid import GRID_MS_DEFAULT, asof_join_book_state, \
    bucket_trades, build_grid
from features.signals import DEFAULT_WINDOWS_STEPS, build_features
from features.target import add_targets

logger = logging.getLogger(__name__)

DEFAULT_SYMBOLS = ["BTC/USD", "ETH/USD", "SOL/USD"]
DEFAULT_HORIZONS_MS = {"100ms": 100, "500ms": 500, "1s": 1000}


def build_dataset(raw_paths: list[Path], symbols: list[str], depth: int,
                   grid_ms: int = GRID_MS_DEFAULT,
                   horizons_ms: dict[str, int] | None = None,
                   ) -> tuple[pl.DataFrame, dict]:
    horizons_ms = horizons_ms or DEFAULT_HORIZONS_MS
    rec = reconstruct(raw_paths, symbols, depth)
    books_df, trades_df = rec.to_polars()
    stats = {
        "frames_seen": rec.frames_seen,
        "book_events": len(rec.book_events),
        "trade_events": len(rec.trade_events),
        "checksum_mismatches": rec.checksum_mismatches,
        "frames_skipped_unsynced": rec.frames_skipped_unsynced,
    }
    if books_df.is_empty():
        raise ValueError("no book events reconstructed from raw_paths")

    grid = build_grid(books_df, grid_ms)
    grid_state = asof_join_book_state(grid, books_df)
    grid_trades = bucket_trades(grid, trades_df, grid_ms)

    # DEFAULT_WINDOWS_STEPS is defined at GRID_MS_DEFAULT; rescale if the
    # caller used a different grid spacing so "500ms" still means 500ms.
    scale = GRID_MS_DEFAULT / grid_ms
    windows_steps = {name: max(1, round(n * scale))
                      for name, n in DEFAULT_WINDOWS_STEPS.items()}

    features = build_features(grid_state, grid_trades, grid_ms,
                               windows_steps)
    features = add_targets(features, horizons_ms, grid_ms)
    stats["grid_rows"] = features.height
    stats["symbols"] = symbols
    stats["grid_ms"] = grid_ms
    stats["windows_steps"] = windows_steps
    stats["horizons_ms"] = horizons_ms
    return features, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--depth", type=int, default=25)
    ap.add_argument("--grid-ms", type=int, default=GRID_MS_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("data/features.parquet"))
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s: %(message)s")

    raw_paths = sorted(args.raw_dir.glob("*.ndjson.gz")) + sorted(
        args.raw_dir.glob("*.ndjson"))
    if not raw_paths:
        raise SystemExit(f"no recorded files found under {args.raw_dir}")

    features, stats = build_dataset(raw_paths, args.symbols, args.depth,
                                     args.grid_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(args.out)
    logger.info("wrote %d rows x %d cols to %s", features.height,
                features.width, args.out)
    for k, v in stats.items():
        logger.info("  %s: %s", k, v)


if __name__ == "__main__":
    main()
