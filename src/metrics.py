"""Evaluation metrics. THE ONLY MODULE PERMITTED TO READ TEST LABELS.

Per instructions.md: test labels must never influence thresholds, hyperparameters
or variant selection. Nothing in this module returns anything a calibration or
tuning path is allowed to consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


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


# --- Evaluation on per-frame score tables (test labels are read here and nowhere else) ---


def load_labels(root: Path, video_id: str) -> np.ndarray:
    """Frame-level 0/1 labels of one ShanghaiTech test video, one entry per original frame."""
    y = np.load(Path(root) / "testing" / "test_frame_mask" / f"{video_id}.npy")
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError(f"{video_id}: labels must be a 1-D 0/1 array")
    return y.astype(np.int64)


def attach_labels(frames: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add `label` and `event_id` (-1 outside events) to a per-frame score table.

    Events come from the full-resolution labels of each video. An event with no
    sampled frame cannot be caught or missed at this stride, so it gets no id and is
    counted in `n_unobservable`.
    """
    out = frames.copy()
    out["label"] = 0
    out["event_id"] = -1
    next_id = n_events = n_unobs = 0
    for vid, g in out.groupby("video_id", sort=False):
        y = load_labels(root, vid)
        fi = g.frame_index.to_numpy()
        if fi.max() >= len(y):
            raise ValueError(f"{vid}: frame_index {fi.max()} beyond {len(y)} labels")
        out.loc[g.index, "label"] = y[fi]
        for e in extract_events(y):
            n_events += 1
            inside = g.index[(fi >= e.start) & (fi <= e.end)]
            if len(inside) == 0:
                n_unobs += 1
                continue
            out.loc[inside, "event_id"] = next_id
            next_id += 1
    return out, {"n_events": n_events, "n_unobservable": n_unobs}


def normal_escalation(df: pd.DataFrame, col: str) -> float:
    """Share of normal (label 0) frames escalated, from 0/1 column `col`."""
    n = df[df.label == 0][col]
    if n.empty:
        raise ValueError("no normal frames")
    return float(n.mean())


def event_recall_frames(df: pd.DataFrame, col: str) -> float:
    """Share of observable events with at least one escalated sampled frame."""
    e = df[df.event_id >= 0].groupby("event_id")[col].max()
    if e.empty:
        raise ValueError("no observable events")
    return float(e.mean())


def operator_view(df: pd.DataFrame, col: str) -> dict[str, float]:
    """What an operator sees: share of frames escalated, precision, share of missed frames with events."""
    esc = df[col] == 1
    ev = df.label == 1
    return {
        "share_escalated": float(esc.mean()),
        "precision": float((esc & ev).sum() / esc.sum()) if esc.any() else float("nan"),
        "miss_share": float((~esc & ev).sum() / (~esc).sum()) if (~esc).any() else float("nan"),
    }


def _ci(samples: np.ndarray, level: float) -> tuple[float, float]:
    lo = (1.0 - level) / 2.0
    return float(np.quantile(samples, lo)), float(np.quantile(samples, 1.0 - lo))


def bootstrap_escalation_ci(
    df: pd.DataFrame, col: str, n_boot: int, seed: int, level: float = 0.95
) -> tuple[float, float]:
    """Percentile CI of normal-frame escalation, resampling whole test videos."""
    n = df[df.label == 0].groupby("video_id")[col].agg(["sum", "count"])
    s, c = n["sum"].to_numpy(float), n["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(n_boot, len(s)))
    return _ci(s[pick].sum(axis=1) / c[pick].sum(axis=1), level)


def bootstrap_recall_ci(
    df: pd.DataFrame, col: str, n_boot: int, seed: int, level: float = 0.95
) -> tuple[float, float]:
    """Percentile CI of event-level recall, resampling events."""
    hit = df[df.event_id >= 0].groupby("event_id")[col].max().to_numpy(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(hit), size=(n_boot, len(hit)))
    return _ci(hit[pick].mean(axis=1), level)


def micro_auc(df: pd.DataFrame, score_col: str = "score") -> float:
    """Frame-level AUC pooled over all frames passed in."""
    return roc_auc(df.label.to_numpy(), df[score_col].to_numpy())


def within_video_auc(df: pd.DataFrame, score_col: str = "score") -> tuple[float, int]:
    """Mean per-video AUC over videos containing both classes, and how many there are."""
    aucs = [
        roc_auc(g.label.to_numpy(), g[score_col].to_numpy())
        for _, g in df.groupby("video_id")
        if g.label.nunique() == 2
    ]
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)
