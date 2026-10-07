"""Per-scene memory bank of normal patch features and position-wise nearest-neighbour matching.

S2 (plan.md): for each grid position, match the test patch to bank patches taken from
the same position only. Features are L2-normalized, so cosine distance is
1 - dot product and nearest neighbour is the largest dot product. k = 1 (fixed, not
tuned). Plain torch matmul, in chunks so a large bank is never held in float32 at once.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch


class Bank:
    """A scene's bank: float16 arrays of shape (n_i, P, D), possibly memory-mapped."""

    def __init__(self, arrays: list[np.ndarray]):
        if not arrays:
            raise ValueError("empty bank")
        shapes = {a.shape[1:] for a in arrays}
        if len(shapes) != 1:
            raise ValueError(f"bank arrays disagree on (P, D): {shapes}")
        self.arrays = arrays
        self.n_positions, self.dim = arrays[0].shape[1], arrays[0].shape[2]
        self.n_frames = int(sum(a.shape[0] for a in arrays))

    def chunks(self, chunk_frames: int) -> Iterator[torch.Tensor]:
        """Yield float32 tensors (<= chunk_frames, P, D) covering the bank in order."""
        buf: list[np.ndarray] = []
        have = 0
        for a in self.arrays:
            start = 0
            while start < a.shape[0]:
                take = min(chunk_frames - have, a.shape[0] - start)
                buf.append(np.asarray(a[start : start + take]))
                have += take
                start += take
                if have == chunk_frames:
                    yield torch.from_numpy(np.concatenate(buf).astype(np.float32))
                    buf, have = [], 0
        if have:
            yield torch.from_numpy(np.concatenate(buf).astype(np.float32))

    def nearest_similarity(self, feats: torch.Tensor, chunk_frames: int) -> torch.Tensor:
        """Largest same-position cosine similarity to the bank: (B, P, D) -> (B, P)."""
        if feats.shape[1:] != (self.n_positions, self.dim):
            raise ValueError(f"features {tuple(feats.shape[1:])} do not match bank")
        f = feats.permute(1, 2, 0)  # (P, D, B)
        best = torch.full((self.n_positions, feats.shape[0]), -float("inf"))
        for chunk in self.chunks(chunk_frames):
            sims = torch.bmm(chunk.permute(1, 0, 2), f)  # (P, c, B)
            best = torch.maximum(best, sims.max(dim=1).values)
        return best.t().contiguous()  # (B, P)

    def patch_distance(self, feats: torch.Tensor, chunk_frames: int) -> torch.Tensor:
        """Cosine distance to the nearest same-position bank patch: (B, P, D) -> (B, P)."""
        return 1.0 - self.nearest_similarity(feats, chunk_frames)
