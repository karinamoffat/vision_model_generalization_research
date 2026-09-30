"""Budget thresholds fitted on normal calibration scores only.

No test data or anomaly label ever reaches this module. See `plan.md` ->
"Budget thresholds" and notes/lit.md #5 (arXiv 2608.15090).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom


def binomial_threshold(
    scores: np.ndarray, alpha: float = 0.05, delta: float = 0.05
) -> float:
    """PAC threshold: false-alarm rate <= alpha w.p. >= 1 - delta over calib draws.

    Picks the largest k (number of calibration scores left above the threshold)
    such that P(Binomial(m, alpha) >= k + 1) >= 1 - delta, and returns the
    (m - k)th smallest score. Escalate when score > threshold.

    The guarantee assumes the m scores are independent draws from a fixed normal
    distribution; measuring how it fails under covariate shift and temporal
    dependence is the point of this study, so callers must pass spaced samples.

    Raises:
        ValueError: if m is too small to certify (alpha, delta), e.g. m < 59 at
            alpha = delta = 0.05.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    m = s.size
    for k in range(m - 1, -1, -1):
        if binom.sf(k, m, alpha) >= 1.0 - delta:
            return float(s[m - k - 1])
    raise ValueError(
        f"too few calibration samples to certify alpha={alpha} at delta={delta}: "
        f"m={m}"
    )


def quantile_threshold(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Plain (1 - alpha) empirical quantile, reported for comparison only."""
    return float(np.quantile(np.asarray(scores, dtype=np.float64), 1.0 - alpha))


def min_calib_samples(alpha: float = 0.05, delta: float = 0.05) -> int:
    """Smallest m for which `binomial_threshold` can certify (alpha, delta)."""
    m = 1
    while binom.sf(0, m, alpha) < 1.0 - delta:
        m += 1
        if m > 10**7:
            raise ValueError(f"no feasible m for alpha={alpha}, delta={delta}")
    return m


def split_conformal_threshold(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Standard split-conformal threshold: the ceil((1-alpha)(m+1))-th smallest score.

    Carries the *marginal* guarantee -- false-alarm rate <= alpha in expectation
    over calibration draws -- rather than `binomial_threshold`'s PAC guarantee,
    which holds for the particular calibration set with probability 1 - delta.
    The marginal version is far less conservative at small m and needs only
    m >= 1/alpha - 1 samples, so it is the operating threshold; the PAC threshold
    is retained to be tested as a certificate. See Vovk (2012) on conditional
    validity for the distinction.

    Raises:
        ValueError: if m is too small for this budget (e.g. m < 19 at alpha=0.05).
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    m = s.size
    idx = math.ceil((1.0 - alpha) * (m + 1))
    if idx > m:
        raise ValueError(
            f"too few calibration samples for a marginal alpha={alpha} threshold: "
            f"m={m}, need m >= {min_calib_samples_marginal(alpha)}"
        )
    return float(s[idx - 1])


def min_calib_samples_marginal(alpha: float = 0.05) -> int:
    """Smallest m for which `split_conformal_threshold` is defined."""
    m = 1
    while math.ceil((1.0 - alpha) * (m + 1)) > m:
        m += 1
        if m > 10**7:
            raise ValueError(f"no feasible m for alpha={alpha}")
    return m


def n_above(scores: np.ndarray, threshold: float) -> int:
    """How many calibration scores sit strictly above the threshold (the `k`)."""
    return int((np.asarray(scores, dtype=np.float64) > threshold).sum())


def realized_rate_beta(m: int, k: int) -> tuple[int, int]:
    """Beta(k+1, m-k) parameters for a threshold's realized false-alarm rate.

    A threshold placed at the (k+1)-th largest of m calibration scores has a
    realized false-alarm rate distributed exactly Beta(k+1, m-k), for ANY
    continuous score distribution -- the rank of the threshold among fresh
    samples is distribution-free. Mean is (k+1)/(m+1). This replaces simulating
    the calibration noise: it is exact, so no seed or sample count is involved.
    """
    if not 0 <= k < m:
        raise ValueError(f"need 0 <= k < m, got k={k}, m={m}")
    return k + 1, m - k
