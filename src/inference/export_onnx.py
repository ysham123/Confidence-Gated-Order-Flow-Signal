"""Exports a trained XGBoost classifier to ONNX.

Only the tree ensemble goes through ONNX, not the calibrator: calibration
here is either a 2-parameter Platt sigmoid or an isotonic lookup+
interpolation, both O(1) and several orders of magnitude cheaper than
walking `n_estimators` trees. Folding it into the ONNX graph wouldn't move
the latency numbers this project benchmarks, and keeping it in plain
Python/NumPy means the calibrator can be refit (isotonic vs Platt) without
touching the exported graph.

    python -m inference.export_onnx --model models/xgb_500ms.json \\
        --n-features 30 --out models/xgb_500ms.onnx
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import onnxmltools
import xgboost as xgb
from onnxmltools.convert.common.data_types import FloatTensorType

logger = logging.getLogger(__name__)


def export(model_path: Path, n_features: int, out_path: Path) -> None:
    model = xgb.XGBClassifier()
    model.load_model(str(model_path))

    onnx_model = onnxmltools.convert_xgboost(
        model, initial_types=[("input", FloatTensorType([None, n_features]))]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnxmltools.utils.save_model(onnx_model, str(out_path))
    logger.info("wrote %s", out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("models/results.json"),
                     help="results.json to read n_features from, if "
                          "--n-features isn't given directly")
    ap.add_argument("--horizon", type=str, default=None)
    ap.add_argument("--n-features", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    logging.basicConfig(level=args.log_level,
                         format="%(asctime)s %(levelname)s: %(message)s")

    n_features = args.n_features
    if n_features is None:
        with open(args.results) as f:
            results = json.load(f)
        horizon = args.horizon or args.model.stem.replace("xgb_", "")
        n_features = len(results[horizon]["feature_names"])

    export(args.model, n_features, args.out)


if __name__ == "__main__":
    main()
