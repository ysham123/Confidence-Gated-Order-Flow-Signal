"""Trains one gradient-boosted classifier per horizon, calibrates it on the
validation set, and reports risk-coverage performance on the held-out test
set at named operating points.

    python -m model.train --features data/features.parquet --out-dir models

Why XGBoost over a neural net: order-flow features are heterogeneous,
low-dimensional (tens, not thousands, of columns), and tabular -- exactly
the regime where gradient-boosted trees consistently match or beat neural
nets, train in seconds instead of requiring a GPU/large-batch pipeline, and
hand back feature importances for free, which matters for a project that
has to explain itself.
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
from sklearn.metrics import roc_auc_score

from model.calibration import fit_calibrator
from model.features_matrix import build_xy
from model.gating import named_operating_points, risk_coverage_curve
from model.splits import apply_split, compute_split_bounds

logger = logging.getLogger(__name__)

XGB_PARAMS = dict(
    max_depth=4, n_estimators=300, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss",
    n_jobs=0,
)


def train_one_horizon(df: pl.DataFrame, horizon_name: str,
                       symbols: list[str], bounds) -> dict:
    train_df, val_df, test_df = apply_split(df, bounds)

    X_train, y_train, _, feat_names = build_xy(train_df, horizon_name,
                                                symbols)
    X_val, y_val, _, _ = build_xy(val_df, horizon_name, symbols)
    X_test, y_test, ret_test, _ = build_xy(test_df, horizon_name, symbols)

    result = {
        "horizon": horizon_name,
        "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
    }
    min_rows = 30
    if len(y_train) < min_rows or len(y_val) < min_rows or len(
            y_test) < min_rows:
        result["skipped_reason"] = (
            f"insufficient rows after dropping nulls (need >= {min_rows} "
            f"per split): train={len(y_train)} val={len(y_val)} "
            f"test={len(y_test)}")
        logger.warning("horizon %s: %s", horizon_name,
                        result["skipped_reason"])
        return result

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    raw_val = model.predict_proba(X_val)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    calibrator = fit_calibrator(raw_val, y_val)
    p_val = calibrator.predict_proba(raw_val)
    p_test = calibrator.predict_proba(raw_test)

    thresholds = np.linspace(0.0, 0.95, 20)
    curve = risk_coverage_curve(p_test, y_test, thresholds, ret_test)
    points = named_operating_points(p_val, p_test, y_test, ret_test)

    result.update({
        "raw_auc_test": float(roc_auc_score(y_test, raw_test)) if len(
            set(y_test)) > 1 else float("nan"),
        "calibration_method": calibrator.method,
        "full_coverage_precision": float((
            (p_test > 0.5).astype(int) == y_test).mean()),
        "risk_coverage_curve": curve,
        "operating_points": [vars(p) for p in points],
        "feature_names": feat_names,
    })
    return model, calibrator, feat_names, result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path,
                     default=Path("data/features.parquet"))
    ap.add_argument("--symbols", nargs="+",
                     default=["BTC/USD", "ETH/USD", "SOL/USD"])
    ap.add_argument("--horizons", nargs="+",
                     default=["100ms", "500ms", "1s"])
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--out-dir", type=Path, default=Path("models"))
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s: %(message)s")

    df = pl.read_parquet(args.features)
    bounds = compute_split_bounds(df, args.train_frac, args.val_frac)
    logger.info("split bounds: train_end=%.3f val_end=%.3f (train_frac=%s "
                "val_frac=%s)", bounds.train_end, bounds.val_end,
                args.train_frac, args.val_frac)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for horizon_name in args.horizons:
        out = train_one_horizon(df, horizon_name, args.symbols, bounds)
        if isinstance(out, dict):  # skipped
            all_results[horizon_name] = out
            continue
        model, calibrator, feat_names, result = out
        all_results[horizon_name] = result

        model.save_model(str(args.out_dir / f"xgb_{horizon_name}.json"))
        with open(args.out_dir / f"calibrator_{horizon_name}.pkl", "wb") as f:
            pickle.dump(calibrator, f)
        logger.info(
            "horizon=%s n_train=%d n_val=%d n_test=%d raw_auc=%.3f "
            "calibration=%s full_coverage_precision=%.3f",
            horizon_name, result["n_train"], result["n_val"],
            result["n_test"], result["raw_auc_test"],
            result["calibration_method"], result["full_coverage_precision"])
        for op in result["operating_points"]:
            logger.info(
                "  [%s] threshold=%.3f coverage=%.1f%% precision=%s "
                "n_fired=%d/%d edge=%s",
                op["name"], op["threshold"], op["coverage"] * 100,
                f"{op['precision']:.3f}" if op["precision"] == op[
                    "precision"] else "n/a",
                op["n_fired"], op["n_total"],
                f"{op['mean_realized_edge']:.6f}" if op[
                    "mean_realized_edge"] is not None else "n/a")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("wrote results to %s", args.out_dir / "results.json")


if __name__ == "__main__":
    main()
