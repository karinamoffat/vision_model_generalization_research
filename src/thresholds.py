"""Budget thresholds fitted on normal calibration scores only.

No test data or anomaly label ever reaches this module. See `plan.md` ->
"Budget thresholds" and notes/lit.md #5 (arXiv 2608.15090).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def binomial_threshold(
    scores: np.ndarray, alpha: float = 0.05, delta: float = 0.05
) -> float:
    """Distribution-free threshold with false-alarm rate <= alpha w.p. >= 1 - delta.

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
