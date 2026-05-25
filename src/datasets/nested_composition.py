"""Nested composition dataset: ((a + b) * c) mod p.

Sequence format: [BOS, a, +, b, *, c, =]
Target format:   [-100, -100, -100, -100, -100, -100, r]

The oracle is *layer-dependent*: Layer 1 should route information from
a, b toward an intermediate sum representation.  Layer 2 should combine
that intermediate with c.  This tests per-layer oracle injection.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("nested_composition")
class NestedCompositionDataset(AbstractTask):
    """All p^3 examples of ((a + b) * c) mod p."""

    def __init__(
        self,
        *,
        p: int = 31,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.p = p
        self.split = split
        self.train_frac = train_frac

        # Tokens: 0..p-1 (numbers), p (BOS), p+1 (+), p+2 (*), p+3 (=)
        self._bos = p
        self._add = p + 1
        self._mul = p + 2
        self._eq = p + 3

        n_total = p**3
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(vocab_size=self.p + 4, seq_len=7)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        a = flat_idx // (self.p * self.p)
        bc = flat_idx % (self.p * self.p)
        b = bc // self.p
        c = bc % self.p

        result = ((a + b) * c) % self.p
        seq = [self._bos, a, self._add, b, self._mul, c, self._eq]

        x = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([-100] * 6 + [result], dtype=torch.long)
        return x, y
