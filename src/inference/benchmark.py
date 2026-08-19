"""End-to-end latency benchmark: feature computation, ONNX inference, and
raw XGBoost inference, each timed separately and in combination, with
warm-up iterations excluded from every reported number.

    python -m inference.benchmark --horizon 500ms --n-runs 5000

p50/p95/p99 use `time.perf_counter_ns()`, the same nanosecond-resolution
monotonic clock throughout, so the different stages are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
import xgboost as xgb

from features.grid import GRID_MS_DEFAULT
from inference.streaming_features import latest_feature_row, to_model_input
from model.gating import confidence as gate_confidence

logger = logging.getLogger(__name__)

BASE_STATE_COLS = [
    "symbol", "grid_ts", "best_bid", "best_ask", "best_bid_qty",
    "best_ask_qty", "n_bid_levels", "n_ask_levels",
    *(f"bid_price_{i}" for i in range(1, 6)),
    *(f"bid_qty_{i}" for i in range(1, 6)),
    *(f"ask_price_{i}" for i in range(1, 6)),
    *(f"ask_qty_{i}" for i in range(1, 6)),
]
BASE_TRADE_COLS = ["symbol", "grid_ts", "trade_count", "trade_volume",
                    "trade_signed_volume"]


def pct(sorted_ns: np.ndarray, p: float) -> float:
    idx = min(len(sorted_ns) - 1, int(len(sorted_ns) * p))
    return float(sorted_ns[idx])


def summarize(name: str, samples_ns: list[int]) -> dict:
    arr = np.sort(np.asarray(samples_ns, dtype=np.float64))
    return {
        "name": name, "n": len(arr),
        "p50_ns": pct(arr, 0.50), "p95_ns": pct(arr, 0.95),
        "p99_ns": pct(arr, 0.99), "max_ns": float(arr[-1]),
        "mean_ns": float(arr.mean()),
    }


def time_calls(fn, n_warmup: int, n_runs: int) -> list[int]:
    for _ in range(n_warmup):
        fn()
    samples = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t0)
    return samples


def run(horizon: str, symbol: str, n_warmup: int, n_runs: int,
        models_dir: Path, features_path: Path, buffer_len: int,
        threshold: float) -> dict:
    with open(models_dir / "results.json") as f:
        results = json.load(f)
    feat_names = results[horizon]["feature_names"]

    df = pl.read_parquet(features_path).filter(pl.col("symbol") == symbol)
    if df.height < buffer_len + 1:
        raise ValueError(f"not enough rows for symbol {symbol} to fill a "
                          f"{buffer_len}-row buffer (have {df.height})")
    tail = df.tail(buffer_len)
    state_buffer = tail.select(BASE_STATE_COLS)
    trades_buffer = tail.select(BASE_TRADE_COLS)
    windows_steps = results[horizon]["windows_steps"] if "windows_steps" in \
        results[horizon] else {"100ms": 1, "500ms": 5, "1s": 10, "5s": 50}

    def compute_features() -> np.ndarray:
        row = latest_feature_row(state_buffer, trades_buffer,
                                  GRID_MS_DEFAULT, windows_steps)
        return to_model_input(row, feat_names, symbol)

    x_sample = compute_features()

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(models_dir / f"xgb_{horizon}.json"))
    with open(models_dir / f"calibrator_{horizon}.pkl", "rb") as f:
        calibrator = pickle.load(f)

    onnx_path = models_dir / f"xgb_{horizon}.onnx"
    session = ort.InferenceSession(str(onnx_path),
                                    providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def onnx_infer_and_gate(x: np.ndarray) -> str:
        out = session.run(None, {input_name: x.reshape(1, -1)})
        raw_p_up = float(out[1][0, 1])
        p_up = float(calibrator.predict_proba(np.array([raw_p_up]))[0])
        conf = float(gate_confidence(np.array([p_up]))[0])
        return "abstain" if conf < threshold else (
            "up" if p_up > 0.5 else "down")

    def raw_infer_and_gate(x: np.ndarray) -> str:
        raw_p_up = float(xgb_model.predict_proba(
            x.astype(np.float64).reshape(1, -1))[0, 1])
        p_up = float(calibrator.predict_proba(np.array([raw_p_up]))[0])
        conf = float(gate_confidence(np.array([p_up]))[0])
        return "abstain" if conf < threshold else (
            "up" if p_up > 0.5 else "down")

    stages = {
        "feature_computation": lambda: compute_features(),
        "onnx_inference_and_gate": lambda: onnx_infer_and_gate(x_sample),
        "raw_predict_inference_and_gate": lambda: raw_infer_and_gate(
            x_sample),
        "end_to_end_onnx": lambda: onnx_infer_and_gate(compute_features()),
        "end_to_end_raw_predict": lambda: raw_infer_and_gate(
            compute_features()),
    }
    summaries = {}
    for name, fn in stages.items():
        samples = time_calls(fn, n_warmup, n_runs)
        summaries[name] = summarize(name, samples)
        logger.info(
            "%-32s p50=%8.0fns p95=%8.0fns p99=%8.0fns max=%10.0fns "
            "(n=%d)", name, summaries[name]["p50_ns"],
            summaries[name]["p95_ns"], summaries[name]["p99_ns"],
            summaries[name]["max_ns"], n_runs)

    return {
        "horizon": horizon, "symbol": symbol, "n_warmup": n_warmup,
        "n_runs": n_runs, "buffer_len": buffer_len, "threshold": threshold,
        "platform": platform.platform(), "processor": platform.processor(),
        "python_version": platform.python_version(),
        "stages": summaries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizon", default="500ms")
    ap.add_argument("--symbol", default="BTC/USD")
    ap.add_argument("--n-warmup", type=int, default=200)
    ap.add_argument("--n-runs", type=int, default=5000)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--features", type=Path,
                     default=Path("data/features.parquet"))
    ap.add_argument("--buffer-len", type=int, default=80)
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s: %(message)s")

    report = run(args.horizon, args.symbol, args.n_warmup, args.n_runs,
                 args.models_dir, args.features, args.buffer_len,
                 args.threshold)
    out = args.out or (args.models_dir / f"latency_{args.horizon}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
