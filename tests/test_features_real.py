"""Checks that need the real backbone and real footage; skipped when either is absent."""

import numpy as np
import pytest
import torch

from src.config import REPO_ROOT
from src.dataset_io import frame_file
from src.features import extract, iter_frames, load_backbone, preprocess

ROOT = REPO_ROOT / "data" / "shanghaitech"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _hub_cached() -> bool:
    from pathlib import Path

    return (Path.home() / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth").is_file()


needs_data = pytest.mark.skipif(not (ROOT / "testing").is_dir(), reason="dataset not present")
needs_model = pytest.mark.skipif(not _hub_cached(), reason="DINOv2 weights not cached")


@needs_data
@needs_model
def test_same_frame_twice_gives_same_features():
    import cv2

    model = load_backbone("dinov2_vits14", "cpu", 4)
    bgr = cv2.imread(str(frame_file(ROOT, "01_0014", 40)))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = preprocess(rgb, (448, 252), MEAN, STD, "area")[None]
    p1, c1 = extract(model, x)
    p2, c2 = extract(model, x)
    assert p1.shape == (1, 576, 384) and c1.shape == (1, 384)
    assert np.allclose(p1.numpy(), p2.numpy(), atol=1e-3)
    assert np.allclose(c1.numpy(), c2.numpy(), atol=1e-3)
    assert np.allclose(np.linalg.norm(p1.numpy(), axis=-1), 1.0, atol=1e-5)  # L2-normalized
    # batching must not change a frame's features beyond float noise
    pb, _ = extract(model, torch.cat([x, x]))
    assert np.allclose(pb[0].numpy(), p1[0].numpy(), atol=1e-3)


@needs_data
def test_frame_iterators_return_expected_indices():
    gen = list(iter_frames(ROOT, "test", "01_0014", 265, 4))
    assert [i for i, _ in gen][:3] == [0, 4, 8] and len(gen) == 67
    assert gen[0][1].shape == (480, 856, 3) and gen[0][1].dtype == np.uint8
    vid = list(iter_frames(ROOT, "train", "09_001", _n_frames("09_001"), 8))
    assert [i for i, _ in vid][:3] == [0, 8, 16]
    with pytest.raises(RuntimeError):  # manifest count wrong -> refuse silently-wrong data
        list(iter_frames(ROOT, "train", "09_001", _n_frames("09_001") + 1, 8))


def _n_frames(video_id: str) -> int:
    import pandas as pd

    m = pd.read_csv(REPO_ROOT / "results" / "data_manifest_shanghaitech.csv", dtype={"video_id": str})
    return int(m[m.video_id == video_id].n_frames.iloc[0])
