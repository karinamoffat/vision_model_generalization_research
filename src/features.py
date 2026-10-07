"""Frame reading, preprocessing, frozen DINOv2 extraction, and the on-disk feature cache.

Everything here is arithmetic on pixels and features: the backbone is frozen and no
test label or score is read. Features are computed in float32, L2-normalized, and
cached as float16 `.npy` per video, keyed by the hash of the feature config and by
the frame stride, so a valid cache is never recomputed (instructions.md).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.config import config_hash
from src.dataset_io import frame_file, npy_shape, train_video_file

INTERP = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
}


def n_sampled(n_frames: int, stride: int) -> int:
    """Number of frames taken at indices 0, stride, 2*stride, ... from n_frames."""
    return math.ceil(n_frames / stride)


def feature_key(feat_cfg: dict) -> str:
    """Cache key: hash of everything that changes the feature values."""
    return config_hash(feat_cfg)


def preprocess(
    rgb: np.ndarray, size_wh: tuple[int, int], mean: list[float], std: list[float], interp: str
) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> (3, h, w) float32, resized and ImageNet-normalized."""
    w, h = size_wh
    if w % 14 or h % 14:
        raise ValueError(f"input size must be multiples of 14, got {w}x{h}")
    img = cv2.resize(rgb, (w, h), interpolation=INTERP[interp])
    x = torch.from_numpy(img).float().div_(255.0)
    x = (x - torch.tensor(mean)) / torch.tensor(std)
    return x.permute(2, 0, 1).contiguous()


def load_backbone(name: str, device: str, threads: int):
    """Frozen DINOv2 from torch hub (weights are cached locally after first use)."""
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    model = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
    return model.to(torch.device(device)).eval()


def extract(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 3, h, w) -> L2-normalized patch tokens (B, P, D) and CLS (B, D), float32."""
    out = model.forward_features(x)
    return (
        F.normalize(out["x_norm_patchtokens"].float(), dim=-1),
        F.normalize(out["x_norm_clstoken"].float(), dim=-1),
    )


def roundtrip_fp16(t: torch.Tensor) -> torch.Tensor:
    """Pass float32 features through float16, as cached features are."""
    return t.half().float()


def iter_frames(
    root: Path, split: str, video_id: str, n_frames: int, stride: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (original_frame_index, RGB uint8 frame) for every `stride`-th frame.

    Test videos are folders of JPGs; training videos are .avi files. Raises if a
    video does not deliver exactly `n_frames` frames, as counted in the manifest.
    """
    if split == "test":
        for i in range(0, n_frames, stride):
            bgr = cv2.imread(str(frame_file(root, video_id, i)))
            if bgr is None:
                raise RuntimeError(f"cannot read frame {i} of {video_id}")
            yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return
    cap = cv2.VideoCapture(str(train_video_file(root, video_id)))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open training video {video_id}")
    i = 0
    try:
        while cap.grab():
            if i % stride == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"cannot decode frame {i} of {video_id}")
                yield i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            i += 1
    finally:
        cap.release()
    if i != n_frames:
        raise RuntimeError(f"{video_id}: decoded {i} frames, manifest says {n_frames}")


def batched(items: Iterator, size: int) -> Iterator[list]:
    batch: list = []
    for it in items:
        batch.append(it)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def features_for_video(
    model,
    frames: Iterator[tuple[int, np.ndarray]],
    prep: dict,
    batch_size: int,
) -> Iterator[tuple[list[int], torch.Tensor, torch.Tensor]]:
    """Yield (frame_indices, patches (B,P,D), cls (B,D)) in float32, batch by batch."""
    for batch in batched(frames, batch_size):
        idx = [i for i, _ in batch]
        x = torch.stack(
            [preprocess(f, tuple(prep["input_size"]), prep["mean"], prep["std"], prep["interp"]) for _, f in batch]
        )
        patches, cls = extract(model, x)
        yield idx, patches, cls


# --- cache ---------------------------------------------------------------------


def cache_paths(cache_root: Path, key: str, stride: int, video_id: str) -> dict[str, Path]:
    d = cache_root / key / f"s{stride}"
    return {
        "patch": d / f"{video_id}.patch.npy",
        "cls": d / f"{video_id}.cls.npy",
        "idx": d / f"{video_id}.idx.npy",
    }


def cache_is_valid(paths: dict[str, Path], n_expected: int, n_patches: int, dim: int) -> bool:
    """A cache entry is valid only if all three files exist with the expected shapes."""
    try:
        return (
            npy_shape(paths["patch"]) == (n_expected, n_patches, dim)
            and npy_shape(paths["cls"]) == (n_expected, dim)
            and npy_shape(paths["idx"]) == (n_expected,)
        )
    except (FileNotFoundError, ValueError, OSError):
        return False


def write_cache(paths: dict[str, Path], patches: np.ndarray, cls: np.ndarray, idx: np.ndarray) -> None:
    """Write all three arrays atomically: each to a temp name, then renamed into place."""
    paths["patch"].parent.mkdir(parents=True, exist_ok=True)
    tmps = {}
    try:
        for name, arr in (("patch", patches), ("cls", cls), ("idx", idx)):
            tmp = paths[name].with_name(paths[name].name + ".tmp")
            with tmp.open("wb") as fh:
                np.save(fh, arr)
            tmps[name] = tmp
        # idx is renamed last: its presence marks a complete entry
        for name in ("patch", "cls", "idx"):
            os.replace(tmps[name], paths[name])
    finally:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)


def extract_to_cache(
    model, root: Path, split: str, video_id: str, n_frames: int, stride: int,
    cache_root: Path, key: str, prep: dict, batch_size: int, n_patches: int, dim: int,
) -> bool:
    """Extract one video's features into the cache unless already valid. True if computed."""
    n = n_sampled(n_frames, stride)
    paths = cache_paths(cache_root, key, stride, video_id)
    if cache_is_valid(paths, n, n_patches, dim):
        return False
    patches = np.empty((n, n_patches, dim), dtype=np.float16)
    cls = np.empty((n, dim), dtype=np.float16)
    idx = np.empty(n, dtype=np.int32)
    k = 0
    for ids, p, c in features_for_video(model, iter_frames(root, split, video_id, n_frames, stride), prep, batch_size):
        b = len(ids)
        patches[k : k + b] = p.numpy().astype(np.float16)
        cls[k : k + b] = c.numpy().astype(np.float16)
        idx[k : k + b] = ids
        k += b
    if k != n:
        raise RuntimeError(f"{video_id}: extracted {k} frames, expected {n}")
    write_cache(paths, patches, cls, idx)
    return True
