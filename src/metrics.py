"""Evaluation metrics. THE ONLY MODULE PERMITTED TO READ TEST LABELS.

Per instructions.md: test labels must never influence thresholds, hyperparameters
or variant selection. Nothing in this module returns anything a calibration or
tuning path is allowed to consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC, tie-corrected. Equals sklearn.metrics.roc_auc_score.

    Implemented independently (not delegating to sklearn) so the unit test that
    compares the two is a real check rather than a tautology.
    """
    y = np.asarray(labels).astype(np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size:
        raise ValueError(f"labels/scores length mismatch: {y.size} vs {s.size}")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC undefined: labels contain only one class")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < s.size:  # average ranks within each tie group
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def escalation_rate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Fraction of NORMAL (label 0) frames whose score exceeds the threshold.

    Anomalous frames are excluded: escalating on a real anomaly is not a false
    alarm, and the budget is a promise about clean footage.
    """
    y = np.asarray(labels).astype(np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size:
        raise ValueError(f"labels/scores length mismatch: {y.size} vs {s.size}")
    normal = s[y == 0]
    if normal.size == 0:
        raise ValueError("no normal frames: escalation rate undefined")
    return float((normal > threshold).mean())


def budget_error(
    labels: np.ndarray, scores: np.ndarray, threshold: float, budget: float
) -> float:
    """Realized escalation on normal frames minus the target budget (H1)."""
    return escalation_rate(labels, scores, threshold) - budget


@dataclass(frozen=True)
class Event:
    """One contiguous run of anomalous frames, as [start, end] inclusive indices."""

    start: int
    end: int

    @property
    def n_frames(self) -> int:
        return self.end - self.start + 1


def extract_events(labels: np.ndarray) -> list[Event]:
    """Each maximal contiguous run of label-1 frames becomes exactly one event."""
    y = np.asarray(labels).astype(np.int64).ravel()
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 0/1")
    padded = np.concatenate(([0], y, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return [Event(int(a), int(b)) for a, b in zip(starts, ends)]


def event_recall(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Fraction of events with at least one scored frame above the threshold."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    events = extract_events(labels)
    if not events:
        raise ValueError("no events in labels: event recall undefined")
    hits = sum(1 for e in events if (s[e.start : e.end + 1] > threshold).any())
    return hits / len(events)


def detection_delay(
    labels: np.ndarray, scores: np.ndarray, threshold: float, fps: float
) -> list[float | None]:
    """Seconds from each event's onset to its first escalation; None if missed."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    s = np.asarray(scores, dtype=np.float64).ravel()
    delays: list[float | None] = []
    for e in extract_events(labels):
        above = np.flatnonzero(s[e.start : e.end + 1] > threshold)
        delays.append(float(above[0] / fps) if above.size else None)
    return delays
