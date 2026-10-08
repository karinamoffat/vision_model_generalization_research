"""Clean-footage evaluation (plan.md experiment step 1): AUC, budget error, event recall.

Joins test labels (inside src/metrics.py only) onto the per-frame scores from
scripts/score_clean.py. Escalation counts normal frames only; recall counts events with
at least one sampled frame. Scenes without enough spaced calib samples for a budget are
left out of that budget (D21).

Usage: python scripts/evaluate_clean.py --config configs/evaluate_clean.yaml
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, load_config, provenance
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


def tag(b: float) -> str:
    return f"b{round(b * 100):02d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    prov = provenance(cfg, require_clean=bool(cfg.get("require_clean_tree", False))).as_columns()
    seed, nb, lvl = cfg["seed"], cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["level"]

    frames = pd.read_csv(REPO_ROOT / cfg["frames_csv"], dtype={"video_id": str, "scene": str})
    df, info = attach_labels(frames, REPO_ROOT / cfg["dataset_root"])
    print(f"{len(df)} frames, {df.video_id.nunique()} videos, {info}", flush=True)

    auc_rows = []
    rng = np.random.default_rng(seed)
    shuf = df.copy()
    shuf["score"] = rng.permutation(df.score.to_numpy())
    w, nw = within_video_auc(df)
    auc_rows += [
        {"level": "pooled", "scene": "all", "kind": "micro", "auc": micro_auc(df), "n": len(df)},
        {"level": "pooled", "scene": "all", "kind": "within_video_mean", "auc": w, "n": nw},
        {"level": "pooled", "scene": "all", "kind": "micro_shuffled_scores", "auc": micro_auc(shuf), "n": len(df)},
    ]
    for scene, g in df.groupby("scene"):
        if g.label.nunique() < 2:
            continue
        ws, nws = within_video_auc(g)
        auc_rows.append({"level": "scene", "scene": scene, "kind": "micro", "auc": micro_auc(g), "n": len(g)})
        auc_rows.append({"level": "scene", "scene": scene, "kind": "within_video_mean", "auc": ws, "n": nws})

    rows = []
    for method, pre in (("split_conformal", ""), ("quantile", "q")):
        for b in cfg["budgets"]:
            col = f"{pre}escalated_{tag(b)}"
            use = df[df[col].notna()]
            groups = [("pooled", "all", use)] + [("scene", s, g) for s, g in use.groupby("scene")]
            for level, scene, g in groups:
                esc = normal_escalation(g, col)
                row = {
                    **prov, "method": method, "budget": b, "level": level, "scene": scene,
                    "n_scenes": g.scene.nunique(), "n_videos": g.video_id.nunique(),
                    "n_normal_frames": int((g.label == 0).sum()),
                    "escalation_normal": esc, "budget_error": esc - b,
                }
                n_ev = g[g.event_id >= 0].event_id.nunique()
                row["n_events"] = n_ev
                if level == "pooled":
                    row["escalation_ci_lo"], row["escalation_ci_hi"] = bootstrap_escalation_ci(g, col, nb, seed, lvl)
                if n_ev:
                    row["event_recall"] = event_recall_frames(g, col)
                    if level == "pooled":
                        row["recall_ci_lo"], row["recall_ci_hi"] = bootstrap_recall_ci(g, col, nb, seed, lvl)
                row.update(operator_view(g, col))
                rows.append(row)

    for path, rows_ in ((cfg["output"]["metrics_csv"], rows), (cfg["output"]["auc_csv"], auc_rows)):
        d = pd.DataFrame(rows_)
        if "commit" not in d:
            d = pd.concat([pd.DataFrame([prov] * len(d)), d], axis=1)
        p = REPO_ROOT / path
        d.to_csv(p, index=False)
        print(f"wrote {p} ({len(d)} rows)", flush=True)


if __name__ == "__main__":
    main()
