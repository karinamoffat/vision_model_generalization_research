"""Unit tests for the bank/calib split, on synthetic manifests."""

import pandas as pd
import pytest

from src.splits import (
    assert_no_leakage,
    eligible,
    make_splits,
    scene_of,
    scene_support,
    spaced_count,
    split_scene,
)


def _train(counts: dict[str, int], n_frames=240, fps=24.0) -> pd.DataFrame:
    rows = []
    for scene, n in counts.items():
        for i in range(1, n + 1):
            rows.append({"video_id": f"{scene}_{i:03d}", "scene": scene, "n_frames": n_frames, "fps": fps})
    return pd.DataFrame(rows)


def test_scene_of_handles_train_and_test_ids():
    assert scene_of("01_068") == "01" and scene_of("12_0175") == "12"


def test_split_is_disjoint_complete_and_balanced():
    ids = [f"05_{i:03d}" for i in range(66)]
    bank, calib = split_scene(ids, 0.5, seed=0, scene="05")
    assert not set(bank) & set(calib)
    assert sorted(bank + calib) == sorted(ids)
    assert len(bank) == 33 and len(calib) == 33


def test_odd_count_rounds_half_up_and_keeps_both_sides_nonempty():
    ids = [f"13_{i:03d}" for i in range(7)]
    bank, calib = split_scene(ids, 0.5, seed=0, scene="13")
    assert (len(bank), len(calib)) == (4, 3)
    bank2, calib2 = split_scene(["03_001", "03_002"], 0.99, seed=0, scene="03")
    assert len(bank2) == 1 and len(calib2) == 1


def test_split_is_deterministic_and_seed_dependent():
    ids = [f"01_{i:03d}" for i in range(83)]
    a = split_scene(ids, 0.5, 0, "01")
    assert a == split_scene(list(reversed(ids)), 0.5, 0, "01")  # input order irrelevant
    assert a != split_scene(ids, 0.5, 1, "01")


def test_one_scene_split_does_not_depend_on_other_scenes():
    both = make_splits(_train({"01": 10, "02": 10}), 0.5, 0)
    only = make_splits(_train({"02": 10}), 0.5, 0)
    pick = lambda df: set(df[(df.scene == "02") & (df.split == "bank")].video_id)
    assert pick(both) == pick(only)


def test_single_video_scene_is_refused():
    with pytest.raises(ValueError):
        split_scene(["04_001"], 0.5, 0, "04")


def test_leakage_checks():
    train = _train({"01": 4, "02": 4})
    sp = make_splits(train, 0.5, 0)
    train_ids = set(train.video_id)
    assert_no_leakage(sp, {"01_0014", "02_0128"}, train_ids)
    with pytest.raises(AssertionError):  # a test ID inside the splits
        assert_no_leakage(sp, {"01_001"}, train_ids)
    with pytest.raises(AssertionError):  # a video missing from the splits
        assert_no_leakage(sp.iloc[1:], {"01_0014"}, train_ids)
    dup = pd.concat([sp, sp.iloc[:1]], ignore_index=True)
    with pytest.raises(AssertionError):  # a video in two rows
        assert_no_leakage(dup, {"01_0014"}, train_ids)


def test_spaced_count():
    assert spaced_count(240, 24.0, 3.0) == 4      # frames 0, 72, 144, 216
    assert spaced_count(241, 24.0, 3.0) == 4
    assert spaced_count(289, 24.0, 3.0) == 5      # frames 0, 72, ..., 288
    assert spaced_count(100, 25.0, 1.0) == 4      # stride 25 -> 0, 25, 50, 75
    assert spaced_count(5, 24.0, 0.01) == 5       # stride floors at 1


def test_scene_support_counts_and_eligibility():
    train = _train({"01": 4}, n_frames=720)       # 4 videos x 720 frames
    sp = make_splits(train, 0.5, 0)
    test = pd.DataFrame(
        [{"video_id": "01_0014", "scene": "01", "n_frames": 300, "fps": float("nan")}]
    )
    (s,) = scene_support(sp, test, [3.0, 1.0])
    assert (s.n_bank_videos, s.n_calib_videos, s.calib_frames) == (2, 2, 1440)
    assert s.m_by_spacing[3.0] == 2 * 10          # 720/72 per video
    assert s.m_by_spacing[1.0] == 2 * 30
    assert (s.n_test_videos, s.test_frames) == (1, 300)
    assert eligible(20, 0.05) and not eligible(18, 0.05)
    assert eligible(99, 0.01) and not eligible(98, 0.01)
