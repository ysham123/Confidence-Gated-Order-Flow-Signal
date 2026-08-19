"""Minimal inference harness: one feature vector in, a gated signal (or an
explicit abstain) out. Composes ONNX Runtime (tree ensemble) with the
Python-side calibrator and confidence gate.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from model.gating import confidence as gate_confidence


@dataclass
class GatedSignal:
    signal: str  # "up" | "down" | "abstain"
    p_up: float
    confidence: float


class GatedOnnxHarness:
    def __init__(self, onnx_path: Path, calibrator_path: Path,
                 threshold: float,
                 providers: list[str] | None = None) -> None:
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        with open(calibrator_path, "rb") as f:
            self.calibrator = pickle.load(f)
        self.threshold = threshold

    def predict(self, x: np.ndarray) -> GatedSignal:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        outputs = self.session.run(None, {self.input_name: x})
        raw_p_up = float(outputs[1][0, 1])
        p_up = float(self.calibrator.predict_proba(
            np.array([raw_p_up]))[0])
        conf = float(gate_confidence(np.array([p_up]))[0])
        if conf < self.threshold:
            return GatedSignal("abstain", p_up, conf)
        return GatedSignal("up" if p_up > 0.5 else "down", p_up, conf)


class RawXgbHarness:
    """Same composition, but calling XGBoost's own `predict_proba` instead
    of ONNX Runtime -- the comparison point for the latency benchmark."""

    def __init__(self, xgb_model, calibrator_path: Path,
                 threshold: float) -> None:
        self.model = xgb_model
        with open(calibrator_path, "rb") as f:
            self.calibrator = pickle.load(f)
        self.threshold = threshold

    def predict(self, x: np.ndarray) -> GatedSignal:
        x = np.asarray(x, dtype=np.float64).reshape(1, -1)
        raw_p_up = float(self.model.predict_proba(x)[0, 1])
        p_up = float(self.calibrator.predict_proba(
            np.array([raw_p_up]))[0])
        conf = float(gate_confidence(np.array([p_up]))[0])
        if conf < self.threshold:
            return GatedSignal("abstain", p_up, conf)
        return GatedSignal("up" if p_up > 0.5 else "down", p_up, conf)
