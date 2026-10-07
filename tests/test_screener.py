"""Tests for the bank matching, smoothing, preprocessing and feature cache (synthetic data)."""

import numpy as np
import pytest
import torch

from src.banks import Bank
from src.features import (
    cache_is_valid,
    cache_paths,
    n_sampled,
    preprocess,
    write_cache,
)
from src.screen import frame_scores, smooth_trailing

P, D = 6, 8


def _unit(rng, *shape):
    x = rng.normal(size=shape).astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _brute(bank_arrays, feats):
    """Reference: for each frame and position, 1 - max dot over same-position bank patches."""
    bank = np.concatenate([a.astype(np.float32) for a in bank_arrays])  # (N, P, D)
    out = np.empty((feats.shape[0], P), dtype=np.float32)
    for b in range(feats.shape[0]):
        for p in range(P):
            out[b, p] = 1.0 - (bank[:, p, :] @ feats[b, p]).max()
    return out


def test_patch_distance_matches_brute_force_across_chunk_boundaries():
    rng = np.random.default_rng(0)
    arrays = [_unit(rng, n, P, D).astype(np.float16) for n in (5, 3, 7)]
    feats = _unit(rng, 4, P, D)
    expected = _brute(arrays, feats)
    bank = Bank(arrays)
    for chunk in (1, 2, 4, 15, 100):  # boundaries fall inside and between arrays
        got = bank.patch_distance(torch.from_numpy(feats), chunk).numpy()
        assert np.allclose(got, expected, atol=1e-5), chunk


def test_identical_patch_has_zero_distance_and_matching_is_position_specific():
    rng = np.random.default_rng(1)
    arr = _unit(rng, 10, P, D).astype(np.float16)
    bank = Bank([arr])
    same = torch.from_numpy(arr[3:4].astype(np.float32))
    assert np.allclose(bank.patch_distance(same, 8).numpy(), 0.0, atol=1e-3)
    # the patch of position 0 moved to position 1 must NOT match perfectly there
    moved = same.clone()
    moved[0, 1] = same[0, 0]
    d = bank.patch_distance(moved, 8).numpy()[0]
    assert d[1] > 1e-3 and d[0] < 1e-3  # position 1 no longer an exact match, 0 still is


def test_frame_score_is_max_patch_distance():
    d = torch.tensor([[0.1, 0.5, 0.2], [0.0, 0.0, 0.9]])
    assert np.allclose(frame_scores(d), [0.5, 0.9])


def test_bank_rejects_mismatched_features():
    rng = np.random.default_rng(2)
    bank = Bank([_unit(rng, 3, P, D).astype(np.float16)])
    with pytest.raises(ValueError):
        bank.patch_distance(torch.from_numpy(_unit(rng, 1, P + 1, D)), 4)
    with pytest.raises(ValueError):
        Bank([])


def test_smooth_trailing():
    s = np.array([3.0, 6.0, 9.0, 12.0, 0.0])
    assert np.allclose(smooth_trailing(s, 1), s)
    assert np.allclose(smooth_trailing(s, 3), [3.0, 4.5, 6.0, 9.0, 7.0])
    with pytest.raises(ValueError):
        smooth_trailing(s, 0)


def test_n_sampled():
    assert n_sampled(264, 4) == 66 and n_sampled(265, 4) == 67 and n_sampled(5, 8) == 1


def test_preprocess_shape_dtype_and_determinism():
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, size=(480, 856, 3), dtype=np.uint8)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    a = preprocess(rgb, (448, 252), mean, std, "area")
    assert a.shape == (3, 252, 448) and a.dtype == torch.float32
    assert torch.equal(a, preprocess(rgb, (448, 252), mean, std, "area"))
    white = np.full((480, 856, 3), 255, dtype=np.uint8)
    w = preprocess(white, (448, 252), mean, std, "area")
    assert np.allclose(w[0].numpy(), (1 - 0.485) / 0.229, atol=1e-5)
    with pytest.raises(ValueError):
        preprocess(rgb, (450, 252), mean, std, "area")


def test_cache_roundtrip_validity_and_atomic_write(tmp_path):
    paths = cache_paths(tmp_path, "abc", 4, "01_0014")
    n = 3
    patches = np.zeros((n, P, D), dtype=np.float16)
    cls = np.zeros((n, D), dtype=np.float16)
    idx = np.arange(n, dtype=np.int32) * 4
    assert not cache_is_valid(paths, n, P, D)
    write_cache(paths, patches, cls, idx)
    assert cache_is_valid(paths, n, P, D)
    assert not cache_is_valid(paths, n + 1, P, D)      # wrong frame count -> recompute
    assert not list(paths["patch"].parent.glob("*.tmp"))  # nothing left half-written
    paths["cls"].unlink()
    assert not cache_is_valid(paths, n, P, D)           # incomplete entry is invalid
