"""Confidence-gated selective prediction: the model only emits a directional
call when calibrated confidence clears a threshold, and abstains otherwise.

Confidence is defined as distance from a coin flip, rescaled to [0, 1]:
`confidence = |p_up - 0.5| * 2`. p_up = 0.5 (no edge either way) maps to
confidence 0; p_up = 0 or 1 (fully certain) maps to confidence 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def confidence(p_up: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(p_up, dtype=float) - 0.5) * 2


def direction(p_up: np.ndarray) -> np.ndarray:
    """1 = predict up, 0 = predict down. Meaningless (but never consumed)
    for abstained rows."""
    return (np.asarray(p_up, dtype=float) > 0.5).astype(int)


@dataclass
class OperatingPoint:
    name: str
    threshold: float
    coverage: float
    precision: float
    n_fired: int
    n_total: int
    mean_realized_edge: float | None = None


def thresholds_for_coverage(p_up_val: np.ndarray, target_coverage: dict[str, float]
                             ) -> dict[str, float]:
    """Picks a confidence threshold per named operating point so that it
    hits roughly the target coverage *on the validation set*, then that
    fixed threshold is applied to test -- coverage targets are tuned on
    val, never on test."""
    conf_val = confidence(p_up_val)
    return {name: float(np.quantile(conf_val, 1 - cov))
            for name, cov in target_coverage.items()}


def evaluate_at_threshold(p_up: np.ndarray, y_true: np.ndarray,
                           threshold: float,
                           target_ret: np.ndarray | None = None
                           ) -> dict:
    conf = confidence(p_up)
    pred_dir = direction(p_up)
    fire = conf >= threshold
    n_fired = int(fire.sum())
    coverage = n_fired / len(p_up) if len(p_up) else float("nan")
    if n_fired == 0:
        precision = float("nan")
        edge = None
    else:
        precision = float((pred_dir[fire] == y_true[fire]).mean())
        edge = None
        if target_ret is not None:
            # sign of the bet times the realized return it earned; correct
            # regardless of direction, this is what a directional trade
            # would have captured before any costs.
            signed = np.where(pred_dir[fire] == 1, 1.0, -1.0)
            edge = float((signed * target_ret[fire]).mean())
    return {
        "threshold": threshold, "coverage": coverage, "precision": precision,
        "n_fired": n_fired, "n_total": len(p_up),
        "mean_realized_edge": edge,
    }


def risk_coverage_curve(p_up: np.ndarray, y_true: np.ndarray,
                         thresholds: np.ndarray,
                         target_ret: np.ndarray | None = None) -> list[dict]:
    return [evaluate_at_threshold(p_up, y_true, t, target_ret)
            for t in thresholds]


def named_operating_points(p_up_val: np.ndarray, p_up_test: np.ndarray,
                            y_test: np.ndarray,
                            target_ret_test: np.ndarray | None = None,
                            target_coverage: dict[str, float] | None = None
                            ) -> list[OperatingPoint]:
    target_coverage = target_coverage or {
        "conservative": 0.10, "moderate": 0.30, "aggressive": 0.60,
    }
    thresholds = thresholds_for_coverage(p_up_val, target_coverage)
    points = []
    for name, t in thresholds.items():
        r = evaluate_at_threshold(p_up_test, y_test, t, target_ret_test)
        points.append(OperatingPoint(
            name=name, threshold=t, coverage=r["coverage"],
            precision=r["precision"], n_fired=r["n_fired"],
            n_total=r["n_total"], mean_realized_edge=r["mean_realized_edge"],
        ))
    return points
