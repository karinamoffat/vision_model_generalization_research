"""S2 frame score and temporal smoothing (plan.md, Screener).

Frame score = largest patch distance in the frame. Smoothing is a trailing mean over
the last `window` sampled frames of ONE video (causal, so it works on a live stream;
the plan did not say whether to centre it, see notes/decisions.md). Near the start of
a video the mean uses the frames available so far.
"""

from __future__ import annotations

import numpy as np
import torch


def frame_scores(patch_dist: torch.Tensor) -> np.ndarray:
    """(B, P) patch distances -> (B,) frame scores (max over positions)."""
    return patch_dist.max(dim=1).values.numpy().astype(np.float64)


def smooth_trailing(scores: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over the last `window` entries, using fewer at the start."""
    if window < 1:
        raise ValueError("window must be >= 1")
    s = np.asarray(scores, dtype=np.float64)
    c = np.cumsum(np.insert(s, 0, 0.0))
    out = np.empty_like(s)
    for i in range(len(s)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def score_stream(
    model,
    frames,
    prep: dict,
    extract_batch: int,
    bank,
    chunk_frames: int,
    score_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and score frames against a bank without storing their features.

    Features are rounded through float16 first, so frames scored on the fly match
    frames scored from the float16 cache. Returns (frame_indices, raw frame scores).
    """
    from src.features import features_for_video, roundtrip_fp16

    idx_out: list[int] = []
    scores: list[np.ndarray] = []
    pend_idx: list[int] = []
    pend: list[torch.Tensor] = []

    def flush() -> None:
        if not pend:
            return
        feats = torch.cat(pend)
        scores.append(frame_scores(bank.patch_distance(feats, chunk_frames)))
        idx_out.extend(pend_idx)
        pend.clear()
        pend_idx.clear()

    for ids, patches, _cls in features_for_video(model, frames, prep, extract_batch):
        pend.append(roundtrip_fp16(patches))
        pend_idx.extend(ids)
        if len(pend_idx) >= score_batch:
            flush()
    flush()
    return np.asarray(idx_out, dtype=np.int32), np.concatenate(scores) if scores else np.empty(0)


def score_cached(bank, patches: np.ndarray, chunk_frames: int, score_batch: int) -> np.ndarray:
    """Raw S2 frame scores for one video's cached float16 patch features (n, P, D)."""
    out: list[np.ndarray] = []
    for start in range(0, patches.shape[0], score_batch):
        feats = torch.from_numpy(np.asarray(patches[start : start + score_batch]).astype(np.float32))
        out.append(frame_scores(bank.patch_distance(feats, chunk_frames)))
    return np.concatenate(out) if out else np.empty(0)
