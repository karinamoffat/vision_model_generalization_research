"""Unit tests for budget thresholds, on synthetic data only.

Acceptance criteria come from instructions.md -> Verification.
"""

import numpy as np
import pytest
from scipy.stats import binom

from src.thresholds import binomial_threshold, min_calib_samples, quantile_threshold


def test_about_38_scores_remain_above_threshold_at_m1000():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=1000)
    thr = binomial_threshold(scores, alpha=0.05, delta=0.05)
    n_above = int((scores > thr).sum())
    assert 36 <= n_above <= 40, n_above


def test_k_is_the_largest_certifiable_choice():
    rng = np.random.default_rng(1)
    scores = np.sort(rng.normal(size=1000))
    thr = binomial_threshold(scores, alpha=0.05, delta=0.05)
    k = int((scores > thr).sum())
    assert binom.sf(k, 1000, 0.05) >= 0.95
    assert binom.sf(k + 1, 1000, 0.05) < 0.95


def test_raises_below_59_samples_at_5_percent():
    rng = np.random.default_rng(2)
    assert min_calib_samples(alpha=0.05, delta=0.05) == 59
    with pytest.raises(ValueError):
        binomial_threshold(rng.normal(size=58), alpha=0.05, delta=0.05)
    binomial_threshold(rng.normal(size=59), alpha=0.05, delta=0.05)


def test_threshold_is_an_observed_calibration_score():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=500)
    thr = binomial_threshold(scores, alpha=0.1, delta=0.05)
    assert np.isclose(scores, thr).any()


def test_tighter_budget_gives_higher_threshold():
    rng = np.random.default_rng(4)
    scores = rng.normal(size=2000)
    thrs = [binomial_threshold(scores, alpha=a) for a in (0.10, 0.05, 0.02, 0.01)]
    assert thrs == sorted(thrs), thrs


def test_realized_false_alarm_rate_respects_budget_in_simulation():
    """Empirical check of the guarantee itself under the i.i.d. assumption."""
    rng = np.random.default_rng(5)
    alpha, trials = 0.05, 300
    violations = 0
    for _ in range(trials):
        calib = rng.normal(size=1000)
        fresh = rng.normal(size=5000)
        thr = binomial_threshold(calib, alpha=alpha, delta=0.05)
        if (fresh > thr).mean() > alpha:
            violations += 1
    assert violations / trials <= 0.05 + 0.03, violations / trials


def test_quantile_threshold_is_looser_than_binomial():
    rng = np.random.default_rng(6)
    scores = rng.normal(size=1000)
    assert quantile_threshold(scores, 0.05) < binomial_threshold(scores, alpha=0.05)
