"""Maps a raw XGBoost score to a calibrated P(up), fit on the *validation*
set only -- never train (the model already fit that) or test (that's for
the risk-coverage evaluation the gate itself has to earn), otherwise the
confidence score bakes in extra information from data it'll later be
scored against.

Isotonic regression is unconstrained (any monotonic step function), so on
a small validation set it can fit a step per point and produce a jagged,
overfit calibration curve. Platt scaling (a 1D logistic regression) has
only two parameters, so it stays well-behaved with little data. This module
picks isotonic once there's enough validation data to support it and falls
back to Platt otherwise, rather than hardcoding one method regardless of
sample size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

MIN_ISOTONIC_N = 300


@dataclass
class Calibrator:
    method: Literal["isotonic", "platt"]
    model: IsotonicRegression | LogisticRegression

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        raw_scores = np.asarray(raw_scores, dtype=float)
        if self.method == "isotonic":
            return self.model.predict(raw_scores)
        return self.model.predict_proba(raw_scores.reshape(-1, 1))[:, 1]


def fit_calibrator(raw_scores_val: np.ndarray, y_val: np.ndarray
                    ) -> Calibrator:
    n = len(y_val)
    if n >= MIN_ISOTONIC_N:
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(raw_scores_val, y_val)
        return Calibrator("isotonic", model)
    model = LogisticRegression()
    model.fit(raw_scores_val.reshape(-1, 1), y_val)
    return Calibrator("platt", model)
