"""Extract the ShanghaiTech members the study needs, then verify them and write a manifest.

Streams the split `shanghaitech.tar.gz` parts straight out of the download zip into
`tar`, extracting only the members listed in the config (test frames, frame-level
labels, training videos). The 15.6 GiB of pixel masks are never written.

Verification (fails loudly on any mismatch):
- file counts equal the counts from the full archive listing;
- every test video has a frame directory and a label file, and nothing else;
- frame files are numbered 0..n-1 with no gaps, and the label length equals n
  (read from the .npy header only; label values are never loaded here);
- the first and last frame of each test video decode, at one shared resolution;
- every training video opens and decodes; fps and size are recorded;
- the pixel-mask directory is absent.

Outputs: a per-video manifest (counts, metadata, content hashes) and per-part
archive hashes, both with run provenance. Extraction is skipped if the target
directories already exist; verification always runs.

Usage: python scripts/extract_shanghaitech.py --config configs/extract_shanghaitech.yaml
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.config import REPO_ROOT, load_config, provenance
from src.dataset_io import (
    digest_files,
    extract_split_tar,
    image_size,
    npy_shape,
    sha256_file,
    split_part_names,
    video_info,
)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"verification failed: {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    prov = provenance(cfg)
    arc = cfg["archive"]
    zip_path = REPO_ROOT / arc["zip"]
    dest = REPO_ROOT / cfg["dest"]
    exp = cfg["expected"]

    targets = [dest / m for m in cfg["members"]]
    if all(t.is_dir() for t in targets):
        print("targets exist; skipping extraction, verifying only")
    else:
        parts = split_part_names(zip_path, arc["part_stem"])
        print(f"extracting {cfg['members']} from {len(parts)} parts ...", flush=True)
        t0 = time.time()
        digests = extract_split_tar(zip_path, parts, dest, cfg["members"], arc["tar_exe"])
        print(f"extracted in {time.time() - t0:.0f}s", flush=True)
        out = REPO_ROOT / cfg["output"]["parts_csv"]
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{**prov.as_columns(), "part": d.name, "n_bytes": d.n_bytes, "sha256": d.sha256}
             for d in digests]
        ).to_csv(out, index=False)
        print(f"wrote {out}")

    root = dest / "shanghaitech"
    frames_dir = root / "testing" / "frames"
    mask_dir = root / "testing" / "test_frame_mask"
    video_dir = root / "training" / "videos"

    check(not (root / "testing" / "test_pixel_mask").exists(), "pixel masks were extracted")

    test_ids = sorted(p.name for p in frames_dir.iterdir() if p.is_dir())
    mask_ids = sorted(p.stem for p in mask_dir.glob("*.npy"))
    check(len(test_ids) == exp["n_test_videos"], f"{len(test_ids)} test videos")
    check(len(mask_ids) == exp["n_frame_masks"], f"{len(mask_ids)} frame masks")
    check(test_ids == mask_ids, "test frame dirs and label files do not pair up")

    rows = []
    n_frames_total = 0
    test_sizes = set()
    for vid in test_ids:
        jpgs = sorted(frames_dir.joinpath(vid).glob("*.jpg"), key=lambda p: int(p.stem))
        n = len(jpgs)
        check([int(p.stem) for p in jpgs] == list(range(n)), f"{vid}: frame numbering gaps")
        (n_label,) = npy_shape(mask_dir / f"{vid}.npy")
        check(n_label == n, f"{vid}: {n} frames but label length {n_label}")
        size = image_size(jpgs[0])
        check(image_size(jpgs[-1]) == size, f"{vid}: first/last frame sizes differ")
        test_sizes.add(size)
        n_frames_total += n
        rows.append({
            **prov.as_columns(), "split": "test", "video_id": vid, "scene": vid.split("_")[0],
            "n_frames": n, "fps": None, "width": size[0], "height": size[1],
            "content_sha256": digest_files(jpgs),
            "label_sha256": sha256_file(mask_dir / f"{vid}.npy"),
        })
    check(n_frames_total == exp["n_test_frames"], f"{n_frames_total} test frames")
    check(len(test_sizes) == 1, f"test frame sizes vary: {test_sizes}")
    print(f"test: {len(test_ids)} videos, {n_frames_total} frames, size {test_sizes}", flush=True)

    videos = sorted(video_dir.glob("*.avi"))
    check(len(videos) == exp["n_train_videos"], f"{len(videos)} training videos")
    t0 = time.time()
    for i, v in enumerate(videos):
        info = video_info(v)
        check(info.n_frames > 0, f"{v.name}: no decodable frames")
        rows.append({
            **prov.as_columns(), "split": "train", "video_id": v.stem, "scene": v.stem.split("_")[0],
            "n_frames": info.n_frames, "fps": info.fps, "width": info.width, "height": info.height,
            "content_sha256": sha256_file(v), "label_sha256": None,
        })
        if (i + 1) % 50 == 0:
            print(f"  train videos checked: {i + 1}/{len(videos)} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = REPO_ROOT / cfg["output"]["manifest_csv"]
    df.to_csv(out, index=False)
    tr = df[df.split == "train"]
    print(f"train: {len(tr)} videos, {int(tr.n_frames.sum())} frames, "
          f"fps {sorted(tr.fps.unique())}, sizes {sorted(set(zip(tr.width, tr.height)))}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
