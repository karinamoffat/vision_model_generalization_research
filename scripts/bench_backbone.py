"""Measure frozen-backbone feature-extraction throughput on this machine.

No dataset involved: runs on synthetic frames of the configured input size, so it
can be run before any data is downloaded. Exists because this machine has no CUDA
GPU (notes/decisions.md D2) and the feasibility of plan.md's corruption grid
depends on the real per-frame cost.

Usage: python scripts/bench_backbone.py --config configs/bench_backbone.yaml
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from src.config import REPO_ROOT, load_config, provenance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    prov = provenance(cfg)
    bench = cfg["bench"]
    feats = cfg["features"]
    h, w = feats["input_size"][1], feats["input_size"][0]
    device = torch.device(feats["device"])

    torch.set_grad_enabled(False)
    model = torch.hub.load(
        "facebookresearch/dinov2", feats["backbone"], verbose=False
    ).to(device)
    model.eval()

    rows = []
    for batch_size in bench["batch_sizes"]:
        x = torch.from_numpy(
            np.random.default_rng(cfg["seed"]).standard_normal(
                (batch_size, 3, h, w), dtype=np.float32
            )
        ).to(device)
        for _ in range(bench["warmup_batches"]):
            model.forward_features(x)
        t0 = time.perf_counter()
        for _ in range(bench["timed_batches"]):
            out = model.forward_features(x)
        elapsed = time.perf_counter() - t0

        n_frames = batch_size * bench["timed_batches"]
        patches = out["x_norm_patchtokens"]
        rows.append(
            {
                **prov.as_columns(),
                "backbone": feats["backbone"],
                "device": str(device),
                "torch_threads": torch.get_num_threads(),
                "input_h": h,
                "input_w": w,
                "batch_size": batch_size,
                "n_patches": patches.shape[1],
                "embed_dim": patches.shape[2],
                "seconds_per_frame": elapsed / n_frames,
                "frames_per_second": n_frames / elapsed,
                "kb_per_frame_float16": patches.shape[1] * patches.shape[2] * 2 / 1024,
            }
        )
        print(
            f"batch={batch_size:2d}  {elapsed / n_frames:.3f} s/frame  "
            f"{n_frames / elapsed:.2f} fps  "
            f"patches={patches.shape[1]}x{patches.shape[2]}"
        )

    out_path = Path(REPO_ROOT) / cfg["output"]["csv"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
