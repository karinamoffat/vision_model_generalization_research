"""Unit tests for budget thresholds, on synthetic data only.

Acceptance criteria come from instructions.md -> Verification.
"""

import numpy as np
import pytest
from scipy.stats import beta, norm

from src.thresholds import (
    min_calib_samples_marginal,
    n_above,
    quantile_threshold,
    realized_rate_beta,
    split_conformal_threshold,
)


def test_quantile_threshold_is_looser_than_split_conformal():
    rng = np.random.default_rng(6)
    scores = rng.normal(size=1000)
    assert quantile_threshold(scores, 0.05) < split_conformal_threshold(scores, 0.05)


def test_split_conformal_leaves_about_5_percent_above_at_m1000():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=1000)
    thr = split_conformal_threshold(scores, alpha=0.05)
    assert 48 <= n_above(scores, thr) <= 52  # ceil(0.95 * 1001) = 951 -> 49 above


def test_split_conformal_threshold_is_an_observed_score():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=500)
    thr = split_conformal_threshold(scores, alpha=0.1)
    assert np.isclose(scores, thr).any()


def test_tighter_budget_gives_higher_threshold():
    rng = np.random.default_rng(4)
    scores = rng.normal(size=2000)
    thrs = [split_conformal_threshold(scores, alpha=a) for a in (0.10, 0.05, 0.02, 0.01)]
    assert thrs == sorted(thrs), thrs


# --- split-conformal (marginal) threshold and the Beta closed form -------------


def test_split_conformal_minimum_samples():
    assert [min_calib_samples_marginal(a) for a in (0.01, 0.02, 0.05, 0.10)] == [
        99,
        49,
        19,
        9,
    ]
    rng = np.random.default_rng(21)
    with pytest.raises(ValueError):
        split_conformal_threshold(rng.normal(size=18), alpha=0.05)
    split_conformal_threshold(rng.normal(size=19), alpha=0.05)


def test_split_conformal_marginal_coverage_holds_on_average():
    """The marginal guarantee: E[false-alarm rate] <= alpha over calib draws."""
    rng = np.random.default_rng(22)
    alpha, m = 0.05, 146
    rates = []
    for _ in range(3000):
        thr = split_conformal_threshold(rng.normal(size=m), alpha=alpha)
        rates.append(1.0 - norm.cdf(thr))  # exact tail mass, no second sample
    assert np.mean(rates) <= alpha
    assert np.mean(rates) > alpha * 0.9  # and is not needlessly conservative


def test_realized_rate_beta_matches_simulation():
    """Beta(k+1, m-k) is exact and distribution-free."""
    rng = np.random.default_rng(23)
    for m, k in ((146, 2), (146, 6), (293, 8), (59, 0)):
        a, b = realized_rate_beta(m, k)
        assert (a, b) == (k + 1, m - k)
        sim = [
            1.0 - norm.cdf(np.sort(rng.normal(size=m))[m - k - 1]) for _ in range(8000)
        ]
        assert np.mean(sim) == pytest.approx(beta.mean(a, b), abs=2e-3)
        assert np.quantile(sim, 0.9) == pytest.approx(beta.ppf(0.9, a, b), abs=3e-3)


def test_realized_rate_beta_is_distribution_free():
    """Same Beta regardless of the score distribution -- ranks carry no scale."""
    rng = np.random.default_rng(24)
    m, k = 146, 6
    a, b = realized_rate_beta(m, k)
    draws = {
        "lognormal": lambda n: rng.lognormal(0, 1, n),
        "pareto": lambda n: rng.pareto(1.5, n),
        "uniform": lambda n: rng.random(n),
    }
    for name, draw in draws.items():
        # rank of the threshold among fresh draws is what matters
        sim = []
        for _ in range(4000):
            cal = np.sort(draw(m))
            fresh = draw(2000)
            sim.append((fresh > cal[m - k - 1]).mean())
        assert np.mean(sim) == pytest.approx(beta.mean(a, b), abs=4e-3), name


def test_realized_rate_beta_rejects_bad_k():
    with pytest.raises(ValueError):
        realized_rate_beta(10, 10)
    with pytest.raises(ValueError):
        realized_rate_beta(10, -1)
