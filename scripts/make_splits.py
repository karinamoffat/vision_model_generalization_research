"""Split the normal training videos into bank and calib, then report what each scene supports.

Reads only the verified manifest (video IDs, frame counts, fps): no test labels or
scores. Asserts that bank, calib and test are disjoint (D19), then writes

- the per-video split, and
- a per-scene table: split sizes, spaced calib count m at each spacing, whether m is
  enough for each budget (split-conformal minimum, plan.md), and test stream size.

The per-scene table is what notes/decisions.md D21 uses to name excluded scenes.

Usage: python scripts/make_splits.py --config configs/make_splits.yaml
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.config import REPO_ROOT, load_config, provenance
from src.splits import assert_no_leakage, eligible, make_splits, scene_support


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg)

    man = pd.read_csv(REPO_ROOT / cfg["manifest_csv"], dtype={"video_id": str, "scene": str})
    train = man[man.split == "train"].drop(columns="split")
    test = man[man.split == "test"]

    sp = make_splits(train, cfg["splits"]["bank_fraction"], cfg["splits"]["split_seed"])
    assert_no_leakage(sp, set(test.video_id), set(train.video_id))
    print(f"split {len(sp)} training videos: "
          f"{(sp.split == 'bank').sum()} bank, {(sp.split == 'calib').sum()} calib; no leakage")

    out = REPO_ROOT / cfg["output"]["splits_csv"]
    sp[["video_id", "scene", "split", "n_frames", "fps"]].assign(**prov.as_columns()).to_csv(
        out, index=False
    )

    spacings = cfg["calibration"]["spacings_seconds"]
    budgets = cfg["calibration"]["budgets"]
    rows = []
    for s in scene_support(sp, test, spacings):
        row = {
            **prov.as_columns(),
            "scene": s.scene,
            "n_bank_videos": s.n_bank_videos,
            "n_calib_videos": s.n_calib_videos,
            "calib_frames": s.calib_frames,
            "n_test_videos": s.n_test_videos,
            "test_frames": s.test_frames,
            "test_seconds_assumed_fps": round(s.test_frames / cfg["test_fps_assumed"], 1),
        }
        for sp_s, m in s.m_by_spacing.items():
            row[f"m_{sp_s:g}s"] = m
            for a in budgets:
                row[f"ok_{sp_s:g}s_{a:.0%}"] = int(eligible(m, a))
        rows.append(row)
    df = pd.DataFrame(rows)
    out2 = REPO_ROOT / cfg["output"]["support_csv"]
    df.to_csv(out2, index=False)

    show = ["scene", "n_bank_videos", "n_calib_videos", "calib_frames"] + [
        f"m_{s:g}s" for s in spacings
    ] + ["n_test_videos", "test_frames"]
    print(df[show].to_string(index=False))
    print(f"\nwrote {out}\nwrote {out2}")


if __name__ == "__main__":
    main()
