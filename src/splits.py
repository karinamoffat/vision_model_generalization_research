"""Bank / calib split of the normal training videos, and what each split can support.

Splits are by whole video, per scene, seeded, and use nothing but video IDs, frame
counts and frame rates from the manifest. No test labels or scores are read here.

`bank` builds the memory of normal; `calib` is the normal footage used to set
cutoffs. The count of spaced `calib` frames per scene (m) decides which budgets a
scene can support (`plan.md` Budget thresholds, `notes/decisions.md` D21).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.thresholds import min_calib_samples_marginal


def scene_of(video_id: str) -> str:
    """Scene prefix of a video ID, e.g. '01_0014' -> '01' (train and test alike)."""
    return video_id.split("_")[0]


def split_scene(
    video_ids: list[str], bank_fraction: float, seed: int, scene: str
) -> tuple[list[str], list[str]]:
    """Split one scene's training videos into (bank, calib), by whole video.

    The shuffle depends only on (seed, scene), so adding or dropping other scenes
    never changes this scene's split. Each side gets at least one video.
    """
    n = len(video_ids)
    if n < 2:
        raise ValueError(f"scene {scene}: need at least 2 videos to split, got {n}")
    ordered = sorted(video_ids)
    rng = np.random.default_rng([seed, int(scene)])
    perm = rng.permutation(n)
    n_bank = min(max(int(math.floor(n * bank_fraction + 0.5)), 1), n - 1)
    bank = sorted(ordered[i] for i in perm[:n_bank])
    calib = sorted(ordered[i] for i in perm[n_bank:])
    return bank, calib


def make_splits(train: pd.DataFrame, bank_fraction: float, seed: int) -> pd.DataFrame:
    """Add a `split` column ('bank' or 'calib') to the training rows of the manifest."""
    parts = []
    for scene, g in train.groupby("scene", sort=True):
        bank, calib = split_scene(list(g.video_id), bank_fraction, seed, scene)
        s = g.copy()
        s["split"] = np.where(s.video_id.isin(bank), "bank", "calib")
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def assert_no_leakage(splits: pd.DataFrame, test_ids: set[str], train_ids: set[str]) -> None:
    """Fail unless bank/calib/test are disjoint and cover exactly what they should.

    Two checks, because training IDs (SS_NNN) and test IDs (SS_NNNN) use different
    formats (D19), so comparing raw strings alone would pass trivially:
    1. provenance: every bank/calib video is a training video and each appears once;
    2. no bank/calib ID appears among the test IDs.
    """
    ids = list(splits.video_id)
    if len(ids) != len(set(ids)):
        raise AssertionError("a video appears in more than one split row")
    if set(ids) != train_ids:
        raise AssertionError("bank + calib do not equal the set of training videos")
    if set(splits[splits.split == "bank"].video_id) & set(
        splits[splits.split == "calib"].video_id
    ):
        raise AssertionError("bank and calib overlap")
    leaked = set(ids) & test_ids
    if leaked:
        raise AssertionError(f"test video IDs found in bank/calib: {sorted(leaked)}")
    if train_ids & test_ids:
        raise AssertionError("a video ID is both a training and a test video")


def spaced_count(n_frames: int, fps: float, spacing_s: float) -> int:
    """Frames taken from one video at one frame every `spacing_s` seconds, from frame 0."""
    stride = max(1, round(fps * spacing_s))
    return math.ceil(n_frames / stride)


@dataclass(frozen=True)
class SceneSupport:
    scene: str
    n_bank_videos: int
    n_calib_videos: int
    calib_frames: int
    m_by_spacing: dict[float, int]
    n_test_videos: int
    test_frames: int


def scene_support(
    splits: pd.DataFrame, test: pd.DataFrame, spacings_s: list[float]
) -> list[SceneSupport]:
    """Per scene: split sizes, spaced calib counts m, and test stream size."""
    out = []
    for scene in sorted(set(splits.scene)):
        g = splits[splits.scene == scene]
        calib = g[g.split == "calib"]
        t = test[test.scene == scene]
        out.append(
            SceneSupport(
                scene=scene,
                n_bank_videos=int((g.split == "bank").sum()),
                n_calib_videos=len(calib),
                calib_frames=int(calib.n_frames.sum()),
                m_by_spacing={
                    sp: int(
                        sum(spaced_count(int(r.n_frames), float(r.fps), sp) for r in calib.itertuples())
                    )
                    for sp in spacings_s
                },
                n_test_videos=len(t),
                test_frames=int(t.n_frames.sum()),
            )
        )
    return out


def eligible(m: int, alpha: float) -> bool:
    """Whether m spaced calib frames are enough to set a split-conformal cutoff at alpha."""
    return m >= min_calib_samples_marginal(alpha)
