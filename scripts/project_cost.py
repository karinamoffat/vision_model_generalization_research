"""Project compute and disk cost of plan.md's experiment grid from measured throughput.

Reads the measured seconds-per-frame from results/bench_backbone.csv (produced by
scripts/bench_backbone.py) and combines it with dataset frame counts from the
config. Exists to answer the scope question in notes/decisions.md Q1 before any
long run is launched.

The frame counts in the config are PUBLISHED figures for ShanghaiTech, not
verified against local files (the dataset is not downloaded). Every output is
therefore a projection, and is labelled as such in the CSV.

Usage: python scripts/project_cost.py --config configs/project_cost.yaml
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import pandas as pd

from src.config import REPO_ROOT, load_config, provenance

GIB = 1024**3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    prov = provenance(cfg)

    bench = pd.read_csv(REPO_ROOT / cfg["bench_csv"])
    # Best observed per-frame cost across batch sizes: the projection should use
    # the configuration we would actually run.
    best = bench.loc[bench["seconds_per_frame"].idxmin()]
    sec_per_frame = float(best["seconds_per_frame"])
    kb_per_frame = float(best["kb_per_frame_float16"])

    ds = cfg["frames"]
    grid = cfg["grid"]
    n_bank = math.ceil(ds["train_frames"] * ds["bank_fraction"] / ds["stride_bank"])
    n_calib = math.ceil(
        ds["train_frames"] * (1 - ds["bank_fraction"]) / ds["stride_calib"]
    )
    n_test = math.ceil(ds["test_frames"] / ds["stride_test"])
    n_variants = grid["n_corruptions"] * grid["n_severities"]

    passes = {
        "bank (one-off)": n_bank,
        "calib (one-off)": n_calib,
        "test clean (one-off)": n_test,
        "test corrupted (full grid)": n_test * n_variants,
    }

    rows = []
    for name, n_frames in passes.items():
        rows.append(
            {
                **prov.as_columns(),
                "projection": "yes",
                "stage": name,
                "n_frames": n_frames,
                "sec_per_frame_measured": sec_per_frame,
                "hours": n_frames * sec_per_frame / 3600.0,
                "cache_gib_if_cached": n_frames * kb_per_frame * 1024 / GIB,
            }
        )
    total = {
        **prov.as_columns(),
        "projection": "yes",
        "stage": "TOTAL",
        "n_frames": sum(r["n_frames"] for r in rows),
        "sec_per_frame_measured": sec_per_frame,
        "hours": sum(r["hours"] for r in rows),
        "cache_gib_if_cached": sum(r["cache_gib_if_cached"] for r in rows),
    }
    rows.append(total)

    out = REPO_ROOT / cfg["output"]["csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"measured {sec_per_frame:.3f} s/frame, {kb_per_frame:.0f} KB/frame fp16")
    print(f"{'stage':32s} {'frames':>10s} {'hours':>8s} {'cache GiB':>10s}")
    for r in rows:
        print(
            f"{r['stage']:32s} {r['n_frames']:10,d} {r['hours']:8.1f} "
            f"{r['cache_gib_if_cached']:10.1f}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
