import numpy as np
import pytest

from model.gating import (
    confidence, direction, evaluate_at_threshold, thresholds_for_coverage,
)


def test_confidence_is_zero_at_coin_flip_and_one_at_certainty():
    p = np.array([0.5, 0.0, 1.0, 0.75, 0.25])
    c = confidence(p)
    np.testing.assert_allclose(c, [0.0, 1.0, 1.0, 0.5, 0.5])


def test_direction_matches_which_side_of_half():
    p = np.array([0.9, 0.1, 0.5, 0.51, 0.49])
    d = direction(p)
    np.testing.assert_array_equal(d, [1, 0, 0, 1, 0])


def test_higher_threshold_never_increases_coverage():
    rng = np.random.default_rng(0)
    p_up = rng.uniform(0, 1, 500)
    y = rng.integers(0, 2, 500)
    prev_coverage = 1.1
    for t in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
        r = evaluate_at_threshold(p_up, y, t)
        assert r["coverage"] <= prev_coverage
        prev_coverage = r["coverage"]


def test_perfect_predictions_give_perfect_precision_at_any_coverage():
    p_up = np.array([0.99, 0.01, 0.95, 0.05, 0.51, 0.49])
    y = np.array([1, 0, 1, 0, 1, 0])  # direction always matches p_up > 0.5
    r = evaluate_at_threshold(p_up, y, threshold=0.0)
    assert r["coverage"] == 1.0
    assert r["precision"] == 1.0


def test_thresholds_for_coverage_hits_target_on_the_fitting_distribution():
    rng = np.random.default_rng(1)
    p_up_val = rng.uniform(0, 1, 5000)
    thresholds = thresholds_for_coverage(p_up_val, {"moderate": 0.30})
    conf_val = confidence(p_up_val)
    achieved = (conf_val >= thresholds["moderate"]).mean()
    assert achieved == pytest.approx(0.30, abs=0.02)
