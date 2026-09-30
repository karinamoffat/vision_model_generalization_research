"""Unit tests for metrics, on synthetic data only."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.metrics import (
    budget_error,
    detection_delay,
    escalation_rate,
    event_recall,
    extract_events,
    roc_auc,
)


@pytest.mark.parametrize("seed", range(5))
def test_auc_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=500)
    scores = rng.normal(size=500) + labels * 0.8
    assert roc_auc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_auc_matches_sklearn_with_heavy_ties():
    rng = np.random.default_rng(10)
    labels = rng.integers(0, 2, size=400)
    scores = rng.integers(0, 4, size=400).astype(float)  # many tied scores
    assert roc_auc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


def test_shuffled_scores_give_auc_near_half():
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 2, size=20000)
    scores = rng.permutation(rng.normal(size=20000) + labels * 2.0)
    assert abs(roc_auc(labels, scores) - 0.5) < 0.02


def test_auc_single_class_raises():
    with pytest.raises(ValueError):
        roc_auc(np.zeros(10), np.arange(10.0))


def test_escalation_rate_counts_normal_frames_only():
    labels = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 9.0, 0.0, 9.0, 9.0])
    # 1 of 4 normal frames is above threshold; the 2 anomalous ones must not count.
    assert escalation_rate(labels, scores, threshold=1.0) == pytest.approx(0.25)


def test_escalation_rate_ignores_anomaly_count_entirely():
    scores_norm = np.zeros(100)
    scores_norm[:5] = 9.0
    for n_anom in (1, 50, 500):
        labels = np.concatenate([np.zeros(100), np.ones(n_anom)])
        scores = np.concatenate([scores_norm, np.full(n_anom, 9.0)])
        assert escalation_rate(labels, scores, 1.0) == pytest.approx(0.05)


def test_budget_error_sign():
    labels = np.zeros(100)
    scores = np.zeros(100)
    scores[:8] = 9.0
    assert budget_error(labels, scores, 1.0, budget=0.05) == pytest.approx(0.03)


def test_strict_inequality_at_threshold():
    labels = np.zeros(4)
    scores = np.array([1.0, 1.0, 1.0, 1.0])
    assert escalation_rate(labels, scores, threshold=1.0) == 0.0


def test_contiguous_runs_become_one_event_each():
    labels = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1])
    events = extract_events(labels)
    assert [(e.start, e.end) for e in events] == [(1, 3), (6, 6), (8, 9)]
    assert [e.n_frames for e in events] == [3, 1, 2]


def test_event_at_sequence_boundaries():
    assert [(e.start, e.end) for e in extract_events(np.array([1, 1, 0, 1]))] == [
        (0, 1),
        (3, 3),
    ]
    assert [(e.start, e.end) for e in extract_events(np.ones(5))] == [(0, 4)]
    assert extract_events(np.zeros(5)) == []


def test_event_recall_needs_only_one_frame_per_event():
    labels = np.array([0, 1, 1, 1, 0, 1, 1])
    scores = np.array([0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0])
    assert event_recall(labels, scores, 1.0) == pytest.approx(0.5)


def test_detection_delay_reports_onset_lag_and_misses():
    labels = np.array([0, 1, 1, 1, 1, 0, 1, 1])
    scores = np.array([0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0])
    delays = detection_delay(labels, scores, 1.0, fps=2.0)
    assert delays == [1.0, None]
