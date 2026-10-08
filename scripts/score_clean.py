"""Clean test scores, thresholds and per-frame escalation (plan.md experiment step 1).

Per scene: score each cached test video against the scene's bank (S2), smooth with the
trailing mean, fit split-conformal (and plain-quantile, for comparison) thresholds on the
scene's spaced calib scores, and write one row per scored test frame.

Reads NO test labels. Evaluation against labels is scripts/evaluate_clean.py.

Usage: python scripts/score_clean.py --config configs/score_clean.yaml
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.banks import Bank
from src.config import REPO_ROOT, load_config, provenance
from src.features import cache_paths, feature_key
from src.screen import score_cached, smooth_trailing
from src.splits import eligible
from src.thresholds import quantile_threshold, spaced_sample_indices, split_conformal_threshold


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tag(b: float) -> str:
    return f"b{round(b * 100):02d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg, require_clean=bool(cfg.get("require_clean_tree", False)))
    ext = load_config(REPO_ROOT / cfg["extract_config"])

    fkey = feature_key(ext["features"])
    feat_cache = REPO_ROOT / ext["cache"]["features_dir"]
    strides, scr = ext["strides"], ext["screener"]
    scenes = cfg["scoring"]["scenes"] or ext["scenes"]
    budgets = cfg["calibration"]["budgets"]
    spacing = cfg["calibration"]["spacing_seconds"]

    sp = pd.read_csv(REPO_ROOT / cfg["splits_csv"], dtype={"video_id": str, "scene": str})
    man = pd.read_csv(REPO_ROOT / cfg["manifest_csv"], dtype={"video_id": str, "scene": str})
    test = man[man.split == "test"]
    calib = pd.read_csv(REPO_ROOT / cfg["calib_scores_csv"], dtype={"video_id": str, "scene": str})

    ids = {s: set(sp[(sp.scene == s)].video_id) for s in scenes}
    test_ids = set(test.video_id)
    if test_ids & set(sp.video_id) or test_ids & set(calib.video_id):
        raise AssertionError("a test video ID appears among bank/calib videos")

    fps_of = dict(zip(sp.video_id, sp.fps))
    frame_parts, thr_rows = [], []
    for scene in scenes:
        t0 = time.time()
        bank_v = sp[(sp.scene == scene) & (sp.split == "bank")]
        bank = Bank([
            np.load(cache_paths(feat_cache, fkey, strides["bank"], v)["patch"], mmap_mode="r")
            for v in bank_v.video_id
        ])

        # spaced calib scores (smoothed, as the screener outputs them), per video
        cal = calib[calib.scene == scene]
        picked = []
        for vid, g in cal.groupby("video_id", sort=False):
            g = g.sort_values("frame_index")
            sel = spaced_sample_indices(len(g), float(fps_of[vid]), spacing, strides["calib"])
            picked.append(g.smoothed_score.to_numpy()[sel])
        spaced = np.concatenate(picked)
        m = len(spaced)

        thr: dict[float, tuple[float, float] | None] = {}
        for b in budgets:
            ok = eligible(m, b)
            thr[b] = (split_conformal_threshold(spaced, b), quantile_threshold(spaced, b)) if ok else None
            thr_rows.append({
                **prov.as_columns(), "scene": scene, "budget": b, "m_spaced": m,
                "spacing_s": spacing, "eligible": ok,
                "threshold_conformal": thr[b][0] if ok else np.nan,
                "threshold_quantile": thr[b][1] if ok else np.nan,
            })

        for r in test[test.scene == scene].itertuples():
            paths = cache_paths(feat_cache, fkey, strides["test"], r.video_id)
            patches = np.load(paths["patch"], mmap_mode="r")
            idx = np.load(paths["idx"])
            raw = score_cached(bank, patches, scr["bank_chunk_frames"], cfg["scoring"]["score_batch"])
            smooth = smooth_trailing(raw, scr["smooth_window"])
            df = pd.DataFrame({
                **prov.as_columns(), "scene": scene, "video_id": r.video_id, "frame_index": idx,
                "condition": "clean", "regime": "none", "corrected": 0,
                "score_raw": raw, "score": smooth,
            })
            for b in budgets:
                t = thr[b]
                df[f"threshold_{tag(b)}"] = t[0] if t else np.nan
                df[f"escalated_{tag(b)}"] = (smooth > t[0]).astype(float) if t else np.nan
                df[f"qthreshold_{tag(b)}"] = t[1] if t else np.nan
                df[f"qescalated_{tag(b)}"] = (smooth > t[1]).astype(float) if t else np.nan
            frame_parts.append(df)
        log(f"scene {scene}: bank {bank.n_frames} frames, m_spaced {m}, "
            f"eligible {[tag(b) for b in budgets if thr[b]]}, {time.time() - t0:.0f}s")

    out = pd.concat(frame_parts, ignore_index=True)
    for path, d in ((cfg["output"]["frames_csv"], out), (cfg["output"]["thresholds_csv"], pd.DataFrame(thr_rows))):
        p = REPO_ROOT / path
        p.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(p, index=False)
        log(f"wrote {p} ({len(d)} rows)")


if __name__ == "__main__":
    main()
