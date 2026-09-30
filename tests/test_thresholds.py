"""Unit tests for budget thresholds, on synthetic data only.

Acceptance criteria come from instructions.md -> Verification.
"""

import numpy as np
import pytest
from scipy.stats import beta, binom, norm

from src.thresholds import (
    binomial_threshold,
    min_calib_samples,
    min_calib_samples_marginal,
    n_above,
    quantile_threshold,
    realized_rate_beta,
    split_conformal_threshold,
)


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


# --- split-conformal (marginal) threshold and the Beta closed form -------------


def test_split_conformal_is_looser_than_pac():
    rng = np.random.default_rng(20)
    scores = rng.normal(size=146)
    marg = split_conformal_threshold(scores, alpha=0.05)
    pac = binomial_threshold(scores, alpha=0.05, delta=0.05)
    assert marg < pac  # marginal guarantee is less conservative
    assert n_above(scores, marg) > n_above(scores, pac)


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


def test_pac_mean_is_far_below_budget_at_small_m():
    """Documents the conservatism that drove the paired-criteria redesign."""
    a, b = realized_rate_beta(146, 2)
    assert beta.mean(a, b) == pytest.approx(0.0204, abs=1e-4)  # vs a 5% budget
