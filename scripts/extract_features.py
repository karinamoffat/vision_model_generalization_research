"""Clean DINOv2 features and calib scores, scene by scene (plan.md experiment step 1).

Per scene, in order:
1. bank videos: extract features, cache (float16 .npy) -- skipped if already valid;
2. calib videos: extract on the fly, score against the scene's bank, keep SCORES ONLY;
3. test videos: extract features, cache.

Resumable: every finished video is skipped on a rerun. No test labels or test scores
are read or produced here. Writes one CSV of calib scores (raw and smoothed) with
provenance; the clean test scores come from the cached features in a later step.

Usage: python scripts/extract_features.py --config configs/extract_features.yaml
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.banks import Bank
from src.config import REPO_ROOT, config_hash, load_config, provenance
from src.features import (
    cache_paths,
    extract_to_cache,
    feature_key,
    iter_frames,
    load_backbone,
    n_sampled,
)
from src.screen import score_stream, smooth_trailing


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def calib_score_path(root: Path, key: str, video_id: str) -> Path:
    return root / key / f"{video_id}.npz"


def calib_scores_valid(path: Path, n_expected: int) -> bool:
    try:
        with np.load(path) as z:
            return z["idx"].shape == (n_expected,) and z["raw"].shape == (n_expected,)
    except (FileNotFoundError, ValueError, OSError, KeyError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg, require_clean=bool(cfg.get("require_clean_tree", False)))

    scr = cfg["screener"]
    if scr["k"] != 1:
        raise ValueError("only k = 1 is implemented (plan.md: fixed, not tuned)")
    strides = cfg["strides"]
    if strides["calib"] != strides["test"]:
        raise ValueError("calib and test strides must match so smoothing spans equal time")

    root = REPO_ROOT / cfg["dataset"]["root"]
    feat_cache = REPO_ROOT / cfg["cache"]["features_dir"]
    score_cache = REPO_ROOT / cfg["cache"]["calib_scores_dir"]
    fkey = feature_key(cfg["features"])
    skey = config_hash(cfg, ["features", "strides", "screener", "dataset"])
    prep = {
        "input_size": cfg["features"]["input_size"],
        "mean": cfg["features"]["mean"],
        "std": cfg["features"]["std"],
        "interp": cfg["features"]["interp"],
    }
    rt = cfg["runtime"]
    n_patches = (prep["input_size"][0] // 14) * (prep["input_size"][1] // 14)

    man = pd.read_csv(REPO_ROOT / cfg["dataset"]["manifest_csv"], dtype={"video_id": str, "scene": str})
    test = man[man.split == "test"]
    sp = pd.read_csv(REPO_ROOT / cfg["dataset"]["splits_csv"], dtype={"video_id": str, "scene": str})

    model = load_backbone(cfg["features"]["backbone"], rt["device"], rt["threads"])
    dim = int(model.embed_dim)
    log(f"feature key {fkey}, score key {skey}, {n_patches} patches x {dim}, scenes {cfg['scenes']}")
    t_start = time.time()

    for scene in cfg["scenes"]:
        bank_v = sp[(sp.scene == scene) & (sp.split == "bank")]
        calib_v = sp[(sp.scene == scene) & (sp.split == "calib")]
        test_v = test[test.scene == scene]
        log(f"scene {scene}: {len(bank_v)} bank, {len(calib_v)} calib, {len(test_v)} test videos")

        for r in bank_v.itertuples():
            t0 = time.time()
            did = extract_to_cache(
                model, root, "train", r.video_id, int(r.n_frames), strides["bank"],
                feat_cache, fkey, prep, rt["extract_batch"], n_patches, dim,
            )
            log(f"  bank  {r.video_id} {'extracted' if did else 'cached'} ({time.time() - t0:.0f}s)")

        bank = Bank([
            np.load(cache_paths(feat_cache, fkey, strides["bank"], r.video_id)["patch"], mmap_mode="r")
            for r in bank_v.itertuples()
        ])
        log(f"  bank for scene {scene}: {bank.n_frames} frames")

        for r in calib_v.itertuples():
            t0 = time.time()
            path = calib_score_path(score_cache, skey, r.video_id)
            n = n_sampled(int(r.n_frames), strides["calib"])
            if calib_scores_valid(path, n):
                log(f"  calib {r.video_id} cached")
                continue
            idx, raw = score_stream(
                model, iter_frames(root, "train", r.video_id, int(r.n_frames), strides["calib"]),
                prep, rt["extract_batch"], bank, scr["bank_chunk_frames"], scr["score_batch"],
            )
            if len(idx) != n:
                raise RuntimeError(f"{r.video_id}: scored {len(idx)} frames, expected {n}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp.npz")
            np.savez(tmp, idx=idx, raw=raw)
            os.replace(tmp, path)
            log(f"  calib {r.video_id} scored {n} frames ({time.time() - t0:.0f}s)")

        for r in test_v.itertuples():
            t0 = time.time()
            did = extract_to_cache(
                model, root, "test", r.video_id, int(r.n_frames), strides["test"],
                feat_cache, fkey, prep, rt["extract_batch"], n_patches, dim,
            )
            log(f"  test  {r.video_id} {'extracted' if did else 'cached'} ({time.time() - t0:.0f}s)")
        log(f"scene {scene} done; {(time.time() - t_start) / 60:.1f} min elapsed")

    rows = []
    for scene in cfg["scenes"]:
        for r in sp[(sp.scene == scene) & (sp.split == "calib")].itertuples():
            with np.load(calib_score_path(score_cache, skey, r.video_id)) as z:
                idx, raw = z["idx"], z["raw"]
            smooth = smooth_trailing(raw, scr["smooth_window"])
            rows.append(pd.DataFrame({
                **prov.as_columns(), "scene": scene, "video_id": r.video_id,
                "frame_index": idx, "raw_score": raw, "smoothed_score": smooth,
            }))
    out = REPO_ROOT / cfg["output"]["calib_scores_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out, index=False)
    log(f"wrote {out} ({len(df)} rows); total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
