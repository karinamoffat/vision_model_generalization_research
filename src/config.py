"""Config loading, hashing, seeding, and run provenance.

Every experiment runs as `python scripts/<step>.py --config configs/<name>.yaml`.
Nothing in `src/` may hardcode a path or a parameter; it all arrives through here.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. Fails loudly rather than defaulting silently."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"config not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a YAML mapping, got {type(cfg).__name__}")
    cfg["_config_path"] = str(p)
    return cfg


def config_hash(cfg: dict[str, Any], keys: list[str] | None = None) -> str:
    """Stable 12-char hash of a config, or of just `keys` (for cache keying).

    Underscore-prefixed keys are excluded so bookkeeping never invalidates a cache.
    """
    subset = {k: cfg[k] for k in keys} if keys else cfg
    clean = {k: v for k, v in sorted(subset.items()) if not k.startswith("_")}
    blob = json.dumps(clean, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def git_commit(require_clean: bool = False) -> str:
    """Current commit hash, suffixed '-dirty' if the tree has uncommitted changes.

    Results CSVs record this. `require_clean=True` refuses to launch an
    experiment from a dirty tree (instructions.md -> Workflow step 4).
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError("cannot read git provenance for this run") from exc
    if status:
        if require_clean:
            raise RuntimeError(
                "refusing to run an experiment from a dirty tree; commit first:\n"
                + status
            )
        return f"{sha}-dirty"
    return sha


def set_seed(seed: int) -> None:
    """Seed every RNG in play and ask torch for deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class RunProvenance:
    """Identity of one run, written into every row of every results CSV."""

    commit: str
    config_hash: str
    config_path: str
    seed: int

    def as_columns(self) -> dict[str, str | int]:
        return {
            "commit": self.commit,
            "config_hash": self.config_hash,
            "config_path": self.config_path,
            "seed": self.seed,
        }


def provenance(cfg: dict[str, Any], require_clean: bool = False) -> RunProvenance:
    seed = cfg.get("seed")
    if seed is None:
        raise ValueError("config must set `seed`")
    set_seed(int(seed))
    return RunProvenance(
        commit=git_commit(require_clean=require_clean),
        config_hash=config_hash(cfg),
        config_path=str(cfg.get("_config_path", "<unknown>")),
        seed=int(seed),
    )
