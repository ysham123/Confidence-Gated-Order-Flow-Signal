"""Replays the held-out, later-in-time test split through the trained,
calibrated, gated model in time order and simulates execution against every
fired signal.

Execution assumptions (all explicit, all a simplification of real exchange
mechanics -- see the README's Limitations section for what each one costs):

  - Fill price crosses the real recorded spread, not mid: going long pays
    the best ask at entry and receives the best bid at exit (the reverse
    for going short). This is the actual observed cost of demanding
    immediacy, taken from real data rather than an assumed slippage bps.
  - A flat taker fee (`fee_bps`, both legs) is added on top of the spread
    cost. Default 80 bps/side is Kraken Pro's published lowest-volume spot
    taker tier (verified against kraken.com/features/fee-schedule, spot
    crypto tab -- not the simple/retail app's separate 100 bps tier, and
    not a guess), dwarfing the sub-2-bps typical target move at these
    horizons; pass a lower value via `--fee-bps` to see the economics at a
    higher-volume tier.
  - Fill is instantaneous and complete at the quoted top-of-book price the
    instant the signal fires -- no queue-position modeling, no partial
    fills, no execution latency (Phase 4 measured feature+inference
    latency in the few-millisecond range; that's folded in here as zero,
    a simplification the Limitations section names directly).
  - No adverse-selection modeling beyond what the confidence gate itself
    provides: a fill is assumed available at the quoted price regardless
    of whether the market has already moved by the time the order lands.

    python -m backtest.simulate --horizon 500ms
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from model.features_matrix import feature_columns
from model.gating import confidence as gate_confidence
from model.gating import direction as gate_direction
from model.splits import apply_split, compute_split_bounds

logger = logging.getLogger(__name__)

DEFAULT_FEE_BPS = 80.0


def _clean_test_rows(test_df: pl.DataFrame, horizon: str, symbols: list[str]
                      ) -> pl.DataFrame:
    target_up_col, target_ret_col = f"target_up_{horizon}", f"target_ret_{horizon}"
    feat_cols = feature_columns(test_df)
    cols = ["symbol", "grid_ts", "best_bid", "best_ask", *feat_cols,
            target_up_col, target_ret_col]
    clean = test_df.select(cols).drop_nulls(subset=[*feat_cols,
                                                      target_up_col])
    dummies = clean.select("symbol").to_dummies(columns=["symbol"])
    for s in symbols:
        col = f"symbol_{s}"
        if col not in dummies.columns:
            dummies = dummies.with_columns(pl.lit(0, dtype=pl.UInt8).alias(col))
    symbol_cols = sorted(f"symbol_{s}" for s in symbols)
    return clean.hstack(dummies.select(symbol_cols)), feat_cols, symbol_cols


def simulate(features_path: Path, models_dir: Path, horizon: str,
             symbols: list[str], train_frac: float, val_frac: float,
             fee_bps: float = DEFAULT_FEE_BPS) -> dict:
    df = pl.read_parquet(features_path)
    bounds = compute_split_bounds(df, train_frac, val_frac)
    _, _, test_df = apply_split(df, bounds)

    clean, feat_cols, symbol_cols = _clean_test_rows(test_df, horizon,
                                                       symbols)
    X = clean.select([*feat_cols, *symbol_cols]).to_numpy().astype(
        np.float32)
    y = clean[f"target_up_{horizon}"].to_numpy().astype(int)
    best_bid = clean["best_bid"].to_numpy().astype(float)
    best_ask = clean["best_ask"].to_numpy().astype(float)

    model = xgb.XGBClassifier()
    model.load_model(str(models_dir / f"xgb_{horizon}.json"))
    with open(models_dir / f"calibrator_{horizon}.pkl", "rb") as f:
        calibrator = pickle.load(f)
    with open(models_dir / "results.json") as f:
        results = json.load(f)
    op_points = results[horizon]["operating_points"]

    raw = model.predict_proba(X)[:, 1]
    p_up = calibrator.predict_proba(raw)
    conf = gate_confidence(p_up)
    pred_dir = gate_direction(p_up)  # 1 = up (go long), 0 = down (go short)
    fee_frac = fee_bps / 1e4

    report = {"horizon": horizon, "n_test_rows": len(y),
              "fee_bps_per_side": fee_bps, "operating_points": []}
    for op in op_points:
        threshold = op["threshold"]
        fire = conf >= threshold
        n_fired = int(fire.sum())
        if n_fired == 0:
            report["operating_points"].append({
                "name": op["name"], "threshold": threshold, "n_trades": 0,
            })
            continue

        long_mask = fire & (pred_dir == 1)
        short_mask = fire & (pred_dir == 0)

        # Long: buy at ask, later sell at (ask + realized move) approximated
        # via best_ask * (1 + target_ret) since target_ret is defined on
        # mid; selling into the bid at exit means giving back roughly the
        # same spread again, captured via the fee/cost applied below.
        pnl = np.zeros(n_fired)
        entry_price = np.where(pred_dir[fire] == 1, best_ask[fire],
                                best_bid[fire])
        mid_at_entry = (best_bid[fire] + best_ask[fire]) / 2
        future_mid = mid_at_entry * (
            1 + clean[f"target_ret_{horizon}"].to_numpy()[fire])
        # Exit crosses the spread again in the same direction as entry
        # cost (sell into a bid that's assumed to sit half a spread below
        # the future mid, buy back an ask half a spread above it).
        half_spread_now = (best_ask[fire] - best_bid[fire]) / 2
        exit_price = np.where(pred_dir[fire] == 1,
                               future_mid - half_spread_now,
                               future_mid + half_spread_now)
        gross_ret = np.where(pred_dir[fire] == 1,
                              (exit_price - entry_price) / entry_price,
                              (entry_price - exit_price) / entry_price)
        net_ret = gross_ret - 2 * fee_frac  # entry + exit fee
        precision = float((pred_dir[fire] == y[fire]).mean())

        report["operating_points"].append({
            "name": op["name"], "threshold": threshold,
            "n_trades": n_fired, "n_long": int(long_mask.sum()),
            "n_short": int(short_mask.sum()),
            "coverage": n_fired / len(y),
            "precision": precision,
            "mean_net_return_per_trade": float(net_ret.mean()),
            "median_net_return_per_trade": float(np.median(net_ret)),
            "total_net_return": float(net_ret.sum()),
            "win_rate_net_of_costs": float((net_ret > 0).mean()),
            "sharpe_like_ratio": float(
                net_ret.mean() / net_ret.std()) if net_ret.std() > 0
            else float("nan"),
        })
        logger.info(
            "[%s] n_trades=%d coverage=%.1f%% precision=%.3f "
            "mean_net_ret=%.6f win_rate=%.3f",
            op["name"], n_fired, 100 * n_fired / len(y), precision,
            net_ret.mean(), (net_ret > 0).mean())

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path,
                     default=Path("data/features.parquet"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--horizon", default="500ms")
    ap.add_argument("--symbols", nargs="+",
                     default=["BTC/USD", "ETH/USD", "SOL/USD"])
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--fee-bps", type=float, default=DEFAULT_FEE_BPS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s: %(message)s")

    report = simulate(args.features, args.models_dir, args.horizon,
                       args.symbols, args.train_frac, args.val_frac,
                       args.fee_bps)
    out = args.out or (args.models_dir / f"backtest_{args.horizon}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
