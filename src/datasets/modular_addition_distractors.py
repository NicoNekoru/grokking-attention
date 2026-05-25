"""Modular addition with random distractor tokens for length generalization.

Format: [BOS, a, b, d₁, d₂, ..., dₙ, =]
Target: (a + b) mod p
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("modular_addition_distractors")
class ModularAdditionDistractors(AbstractTask):
    """Modular addition with a variable number of distractor tokens."""

    def __init__(
        self,
        *,
        p: int = 113,
        num_distractors: int = 2,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.p = p
        self.num_distractors = num_distractors
        self.split = split
        self.train_frac = train_frac

        # Tokens: 0..p-1 (numbers), p (BOS), p+1 (=), p+2..p+2+V (distractors)
        # We'll use a small set of distractor types to keep vocab manageable
        self._bos = p
        self._eq = p + 1
        self._dist_start = p + 2
        self._n_dist_types = 10

        n_total = p * p
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(
            vocab_size=self.p + 2 + self._n_dist_types,
            seq_len=3 + self.num_distractors + 1, # BOS, a, b, dists, =
        )

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        a = flat_idx // self.p
        b = flat_idx % self.p
        result = (a + b) % self.p

        # Deterministic distractors seeded per example for reproducibility
        gen = torch.Generator().manual_seed(flat_idx)
        dists = torch.randint(
            self._dist_start,
            self._dist_start + self._n_dist_types,
            (self.num_distractors,),
            generator=gen,
        ).tolist()

        seq = [self._bos, a, b] + dists + [self._eq]
        x = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([-100] * (len(seq) - 1) + [result], dtype=torch.long)
        return x, y
