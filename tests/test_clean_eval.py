"""Unit tests for the clean-scoring and evaluation helpers, on synthetic data only."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.banks import Bank
from src.metrics import (
    attach_labels,
    bootstrap_escalation_ci,
    bootstrap_recall_ci,
    event_recall_frames,
    micro_auc,
    normal_escalation,
    operator_view,
    within_video_auc,
)
from src.screen import score_cached
from src.thresholds import spaced_sample_indices


def test_spaced_indices_step_from_fps_and_stride():
    # 24 fps, 3 s, stride 4 -> every 18th sampled frame
    assert spaced_sample_indices(100, fps=24, spacing_s=3.0, stride=4).tolist() == [0, 18, 36, 54, 72, 90]
    # 25 fps -> 75 frames / 4 = 18.75 -> every 19th sampled frame (76 frames >= 3 s)
    assert spaced_sample_indices(40, fps=25, spacing_s=3.0, stride=4).tolist() == [0, 19, 38]
    # never closer than the requested spacing
    for fps in (24, 25):
        step = spaced_sample_indices(500, fps, 3.0, 4)[1]
        assert step * 4 / fps >= 3.0 - 1e-9


def test_score_cached_matches_brute_force():
    rng = np.random.default_rng(0)

    def unit(shape):
        a = rng.normal(size=shape).astype(np.float32)
        return (a / np.linalg.norm(a, axis=-1, keepdims=True)).astype(np.float16)

    bank_arrays = [unit((5, 6, 8)), unit((4, 6, 8))]
    test = unit((7, 6, 8))
    bank = Bank(bank_arrays)
    got = score_cached(bank, test, chunk_frames=3, score_batch=2)
    allb = np.concatenate(bank_arrays).astype(np.float32)  # (9, 6, 8)
    t = test.astype(np.float32)
    want = []
    for f in t:
        d = 1.0 - np.einsum("pd,npd->np", f, allb).max(axis=0)  # nearest same-position
        want.append(d.max())
    assert got.shape == (7,)
    assert np.allclose(got, want, atol=1e-5)


def _write_labels(root: Path, video_id: str, y: np.ndarray) -> None:
    d = root / "testing" / "test_frame_mask"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{video_id}.npy", y.astype(np.uint8))


def _frames(video_id, idx, escalated, scene="01"):
    return pd.DataFrame(
        {"video_id": video_id, "scene": scene, "frame_index": idx,
         "score": np.linspace(0, 1, len(idx)), "esc": escalated}
    )


def test_attach_labels_assigns_events_and_flags_unobservable(tmp_path):
    y = np.zeros(40, dtype=np.uint8)
    y[8:13] = 1            # event A, sampled at 8, 12
    y[21:23] = 1           # event B, no frame divisible by 4 inside [21, 22]
    y[32:40] = 1           # event C runs to the last frame
    _write_labels(tmp_path, "01_0001", y)
    f = _frames("01_0001", np.arange(0, 40, 4), np.zeros(10, int))
    out, info = attach_labels(f, tmp_path)
    assert out.label.tolist() == y[np.arange(0, 40, 4)].tolist()
    assert info == {"n_events": 3, "n_unobservable": 1}
    ids = out.event_id.to_numpy()
    assert len(set(ids[ids >= 0])) == 2       # A and C only
    assert (ids[out.frame_index.isin([8, 12])] == ids[out.frame_index == 8][0]).all()
    assert ids[out.label == 0].max() == -1


def test_attach_labels_rejects_frame_index_beyond_labels(tmp_path):
    _write_labels(tmp_path, "01_0001", np.zeros(10))
    with pytest.raises(ValueError):
        attach_labels(_frames("01_0001", np.array([0, 4, 12]), np.zeros(3, int)), tmp_path)


def _labelled():
    rows = []
    for v in range(20):
        for i in range(10):
            lab = 1 if i in (4, 5) else 0
            rows.append((f"v{v}", "01", i * 4, lab, 100 * v + 1 + (v * 2 + i * 3) % 7 if lab == 0 else 0))
    df = pd.DataFrame(rows, columns=["video_id", "scene", "frame_index", "label", "x"])
    df["event_id"] = np.where(df.label == 1, df.video_id.str[1:].astype(int), -1)
    df["score"] = np.where(df.label == 1, 5.0, 1.0)
    df["esc"] = 0
    df.loc[(df.video_id.isin([f"v{k}" for k in range(5)])) & (df.label == 0) & (df.frame_index == 0), "esc"] = 1
    df.loc[(df.label == 1) & (df.video_id.isin([f"v{k}" for k in range(10)])), "esc"] = 1
    return df


def test_escalation_and_recall_use_the_right_frames():
    df = _labelled()
    assert normal_escalation(df, "esc") == pytest.approx(5 / (20 * 8))
    assert event_recall_frames(df, "esc") == pytest.approx(0.5)  # 10 of 20 events caught


def test_operator_view():
    df = _labelled()
    ov = operator_view(df, "esc")
    n_esc = int(df.esc.sum())            # 5 false + 20 on event frames
    assert ov["share_escalated"] == pytest.approx(n_esc / len(df))
    assert ov["precision"] == pytest.approx(20 / n_esc)
    not_esc = df[df.esc == 0]
    assert ov["miss_share"] == pytest.approx((not_esc.label == 1).mean())


def test_operator_view_no_escalations_is_nan_precision():
    df = _labelled()
    df["esc"] = 0
    assert np.isnan(operator_view(df, "esc")["precision"])


def test_bootstrap_is_seeded_and_brackets_point_estimate():
    df = _labelled()
    a = bootstrap_escalation_ci(df, "esc", n_boot=300, seed=1)
    b = bootstrap_escalation_ci(df, "esc", n_boot=300, seed=1)
    assert a == b
    assert a[0] <= normal_escalation(df, "esc") <= a[1]
    r = bootstrap_recall_ci(df, "esc", n_boot=300, seed=1)
    assert r[0] <= event_recall_frames(df, "esc") <= r[1]


def test_auc_helpers():
    df = _labelled()
    assert micro_auc(df) == pytest.approx(1.0)
    auc, n = within_video_auc(df)
    assert auc == pytest.approx(1.0) and n == 20
    shuffled = df.copy()
    shuffled["score"] = np.random.default_rng(0).permutation(df.score.to_numpy())
    assert abs(micro_auc(shuffled) - 0.5) < 0.15


def test_scoring_script_never_touches_labels():
    src = (Path(__file__).resolve().parent.parent / "scripts" / "score_clean.py").read_text()
    for banned in ("src.metrics", "test_frame_mask", "load_labels", "attach_labels"):
        assert banned not in src
