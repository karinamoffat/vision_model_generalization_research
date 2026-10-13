"""Label-free diagnostics for the clean budget failure (decisions.md D28). See the config header.

Usage: python scripts/diagnose_shift.py --config configs/diagnose_shift.yaml
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch

from src.banks import Bank
from src.config import REPO_ROOT, load_config, provenance
from src.dataset_io import frame_file, train_video_file
from src.features import cache_paths, feature_key, features_for_video, load_backbone, roundtrip_fp16
from src.screen import frame_scores


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def position_free_scores(bank_flat: np.ndarray, feats: torch.Tensor, chunk_patches: int) -> np.ndarray:
    """Frame score when each patch may match a bank patch at ANY grid position."""
    n, p, d = feats.shape
    q = feats.reshape(n * p, d)
    best = torch.full((n * p,), -float("inf"))
    for s in range(0, len(bank_flat), chunk_patches):
        c = torch.from_numpy(bank_flat[s : s + chunk_patches].astype(np.float32))
        best = torch.maximum(best, (q @ c.T).max(dim=1).values)
    return frame_scores((1.0 - best).reshape(n, p))


def read_train_frames(root, video_id: str, positions: list[int]) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(train_video_file(root, video_id)))
    out = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {pos} of {video_id}")
        out.append((pos, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def median_image(frames: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA) for f in frames]
    return np.median(np.stack(small), axis=0).astype(np.float32)


def align(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation (dx, dy, in work pixels) and phase-correlation response between two images."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64), win)
    return float(dx), float(dy), float(resp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg, require_clean=bool(cfg.get("require_clean_tree", False))).as_columns()
    ext = load_config(REPO_ROOT / cfg["extract_config"])
    root = REPO_ROOT / ext["dataset"]["root"]
    fkey = feature_key(ext["features"])
    feat_cache = REPO_ROOT / ext["cache"]["features_dir"]
    strides, scr = ext["strides"], ext["screener"]
    prep = {k: ext["features"][k] for k in ("input_size", "mean", "std", "interp")}
    t12 = cfg["tests_1_2"]

    sp = pd.read_csv(REPO_ROOT / cfg["splits_csv"], dtype={"video_id": str, "scene": str})
    man = pd.read_csv(REPO_ROOT / cfg["manifest_csv"], dtype={"video_id": str, "scene": str})
    test = man[man.split == "test"]
    model = load_backbone(ext["features"]["backbone"], ext["runtime"]["device"], ext["runtime"]["threads"])

    def feats_of(frames):
        return torch.cat([roundtrip_fp16(p) for _, p, _ in features_for_video(model, iter(frames), prep, 1)])

    # ---- tests 1 and 2 ---------------------------------------------------------
    rows = []
    rng = np.random.default_rng(cfg["seed"])
    for scene in t12["scenes"]:
        t0 = time.time()
        bank_v = sp[(sp.scene == scene) & (sp.split == "bank")].video_id
        bank_arrays = [
            np.asarray(np.load(cache_paths(feat_cache, fkey, strides["bank"], v)["patch"], mmap_mode="r")[:: t12["bank_subsample"]])
            for v in bank_v
        ]
        bank = Bank(bank_arrays)
        bank_flat = np.concatenate([a.reshape(-1, a.shape[-1]) for a in bank_arrays])

        def score_both(feats: torch.Tensor, source: str, ids: list) -> None:
            bs = t12["score_batch"]
            same = np.concatenate([
                frame_scores(bank.patch_distance(feats[i : i + bs], scr["bank_chunk_frames"]))
                for i in range(0, len(feats), bs)
            ])
            free = np.concatenate([
                position_free_scores(bank_flat, feats[i : i + bs], t12["free_chunk_patches"])
                for i in range(0, len(feats), bs)
            ])
            for k, item in enumerate(ids):
                rows.append({**prov, "scene": scene, "source": source, "item": item,
                             "same_position": same[k], "position_free": free[k]})

        # test frames, from the feature cache
        tv = test[test.scene == scene].video_id.tolist()
        pool = [(v, j) for v in tv for j in range(len(np.load(cache_paths(feat_cache, fkey, strides["test"], v)["idx"])))]
        pick = [pool[i] for i in np.linspace(0, len(pool) - 1, t12["n_test_frames"]).astype(int)]
        tf = torch.from_numpy(np.stack([
            np.asarray(np.load(cache_paths(feat_cache, fkey, strides["test"], v)["patch"], mmap_mode="r")[j]).astype(np.float32)
            for v, j in pick
        ]))
        score_both(tf, "test", [f"{v}:{j}" for v, j in pick])

        # calib frames, re-extracted from the training videos (original, then JPEG re-encodings)
        cv_ = sp[(sp.scene == scene) & (sp.split == "calib")]
        chosen = cv_.iloc[np.linspace(0, len(cv_) - 1, min(t12["n_calib_videos"], len(cv_))).astype(int)]
        frames, ids = [], []
        for r in chosen.itertuples():
            pos = sorted(rng.choice(r.n_frames, size=t12["n_calib_per_video"], replace=False).tolist())
            for p_, f in read_train_frames(root, r.video_id, pos):
                frames.append((p_, f))
                ids.append(f"{r.video_id}:{p_}")
        score_both(feats_of(frames), "calib", ids)
        for q in t12["jpeg_qualities"]:
            score_both(feats_of([(p_, jpeg_roundtrip(f, q)) for p_, f in frames]), f"calib_jpeg{q}", ids)
        log(f"tests 1-2 scene {scene}: bank {bank.n_frames} frames, {len(tf)} test + {len(frames)} calib frames, {time.time() - t0:.0f}s")

    scores = pd.DataFrame(rows)
    long = scores.melt(id_vars=["scene", "source"], value_vars=["same_position", "position_free"],
                       var_name="method", value_name="score")
    summ = (long.groupby(["scene", "source", "method"]).score
            .agg(n="size", q05=lambda x: x.quantile(0.05), median="median", q95=lambda x: x.quantile(0.95))
            .reset_index())
    piv = summ.pivot_table(index=["scene", "method"], columns="source", values="median")
    ratio = (piv["test"] / piv["calib"]).rename("test_over_calib_median").reset_index()
    summ = summ.merge(ratio, on=["scene", "method"])
    summ = pd.concat([pd.DataFrame([prov] * len(summ)), summ], axis=1)

    # ---- test 3: view alignment in every scene ---------------------------------
    t3, view_rows = cfg["test_3"], []
    size = tuple(t3["work_size"])

    def sample(df_: pd.DataFrame, n: int, kind: str) -> list[np.ndarray]:
        out = []
        vids = df_.iloc[np.linspace(0, len(df_) - 1, min(n, len(df_))).astype(int)]
        for k, r in enumerate(vids.itertuples()):
            pos = int(r.n_frames * (k % 5 + 0.5) / 5)
            if kind == "test":
                out.append(cv2.cvtColor(cv2.imread(str(frame_file(root, r.video_id, pos))), cv2.COLOR_BGR2RGB))
            else:
                out.append(read_train_frames(root, r.video_id, [pos])[0][1])
        return out

    for scene in sorted(sp.scene.unique()):
        tv = test[test.scene == scene]
        if tv.empty:
            continue
        n = t3["n_frames_per_source"]
        bank_img = median_image(sample(sp[(sp.scene == scene) & (sp.split == "bank")], n, "train"), size)
        calib_img = median_image(sample(sp[(sp.scene == scene) & (sp.split == "calib")], n, "train"), size)
        test_img = median_image(sample(tv, n, "test"), size)
        for name, a, b in (("train_bank_vs_calib", bank_img, calib_img), ("train_bank_vs_test", bank_img, test_img)):
            dx, dy, resp = align(a, b)
            view_rows.append({
                **prov, "scene": scene, "pair": name, "shift_x": dx, "shift_y": dy,
                "shift_px_856_wide": float(np.hypot(dx, dy) * 856 / size[0]), "phase_response": resp,
                "ncc": float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]),
                "mean_gray_diff": float(b.mean() - a.mean()),
            })
        log(f"test 3 scene {scene} done")

    outs = ((cfg["output"]["scores_csv"], scores), (cfg["output"]["summary_csv"], summ),
            (cfg["output"]["view_csv"], pd.DataFrame(view_rows)))
    for path, d in outs:
        (REPO_ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(REPO_ROOT / path, index=False)
        log(f"wrote {path} ({len(d)} rows)")


if __name__ == "__main__":
    main()
