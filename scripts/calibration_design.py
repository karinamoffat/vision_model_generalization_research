"""Calibration design table: what each budget needs, and what it will deliver.

Replaces the earlier simulation with the exact closed form: a threshold at the
(k+1)-th largest of m calibration scores has realized false-alarm rate distributed
Beta(k+1, m-k), for any continuous score distribution. So no seed or sample count
enters these numbers.

Produces the per-budget eligibility rule and the expected clean escalation for
both threshold methods, which prereg.md's paired criteria are written against.

Usage: python scripts/calibration_design.py --config configs/calibration_design.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

from src.config import REPO_ROOT, load_config, provenance
from src.thresholds import (
    binomial_threshold,
    min_calib_samples,
    min_calib_samples_marginal,
    n_above,
    realized_rate_beta,
    split_conformal_threshold,
)


def k_for(method: str, m: int, alpha: float, delta: float) -> int | None:
    """k the method would choose at this m, via the real implementation.

    Uses a deterministic dummy score vector: k depends only on ranks, not values,
    so this reads k out of the shipped code rather than re-deriving the formula.
    """
    dummy = np.arange(m, dtype=np.float64)
    try:
        if method == "pac":
            return n_above(dummy, binomial_threshold(dummy, alpha=alpha, delta=delta))
        return n_above(dummy, split_conformal_threshold(dummy, alpha=alpha))
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg)
    delta = cfg["calibration"]["delta"]

    # Projected spaced-sample count per scene, from the split and spacing.
    ds = cfg["frames"]
    per_scene = ds["train_frames"] / ds["scenes"]
    m_by_spacing = {
        sp: int(per_scene * cfg["calibration"]["calib_fraction"] / (ds["fps"] * sp))
        for sp in cfg["calibration"]["spacings_seconds"]
    }

    rows = []
    for alpha in cfg["calibration"]["budgets"]:
        for method, min_m in (
            ("marginal", min_calib_samples_marginal(alpha)),
            ("pac", min_calib_samples(alpha, delta)),
        ):
            for spacing, m in m_by_spacing.items():
                k = k_for(method, m, alpha, delta)
                row = {
                    **prov.as_columns(),
                    "closed_form": "beta",
                    "method": method,
                    "budget": alpha,
                    "delta": delta if method == "pac" else "",
                    "spacing_s": spacing,
                    "m_projected": m,
                    "m_min_required": min_m,
                    "eligible": int(m >= min_m),
                    "k": "" if k is None else k,
                }
                if k is not None:
                    a, b = realized_rate_beta(m, k)
                    row |= {
                        "clean_rate_mean": beta.mean(a, b),
                        "clean_rate_p10": beta.ppf(0.10, a, b),
                        "clean_rate_p90": beta.ppf(0.90, a, b),
                        "conservatism_ratio": beta.mean(a, b) / alpha,
                    }
                else:
                    row |= {
                        "clean_rate_mean": "",
                        "clean_rate_p10": "",
                        "clean_rate_p90": "",
                        "conservatism_ratio": "",
                    }
                rows.append(row)

    out = REPO_ROOT / cfg["output"]["csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"calib_fraction={cfg['calibration']['calib_fraction']:.0%}, "
          f"projected m per scene: " + ", ".join(f"{s}s->{m}" for s, m in m_by_spacing.items()))
    print(f"\n{'method':>9s} {'budget':>7s} {'spacing':>8s} {'m':>5s} {'m_min':>6s} "
          f"{'k':>4s} {'clean mean':>11s} {'p10-p90':>16s} {'vs budget':>10s}")
    for r in rows:
        if not r["eligible"]:
            print(f"{r['method']:>9s} {r['budget']:7.0%} {r['spacing_s']:7.0f}s "
                  f"{r['m_projected']:5d} {r['m_min_required']:6d}   -- INELIGIBLE")
            continue
        print(f"{r['method']:>9s} {r['budget']:7.0%} {r['spacing_s']:7.0f}s "
              f"{r['m_projected']:5d} {r['m_min_required']:6d} {r['k']:4d} "
              f"{r['clean_rate_mean']:10.2%} {r['clean_rate_p10']:7.2%}-{r['clean_rate_p90']:6.2%} "
              f"{r['conservatism_ratio']:9.2f}x")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
