"""Varied-operator dataset: a [OP] b = r (mod p), OP in {+, x}.

Sequence format: [BOS, a, OP, b, =]
Target format:   [-100, -100, -100, -100, r]

The operator is sampled uniformly per example.  The oracle is
input-dependent: the = query must attend to positions 1, 2, 3
(both operands AND the operator).  No single fixed prior works.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("varied_operator")
class VariedOperatorDataset(AbstractTask):
    """All 2 * p^2 examples of modular {addition, multiplication}, split deterministically."""

    def __init__(
        self,
        *,
        p: int = 59,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.p = p
        self.split = split
        self.train_frac = train_frac

        # Tokens: 0..p-1 (numbers), p (BOS), p+1 (+), p+2 (x), p+3 (=)
        self._bos = p
        self._add = p + 1
        self._mul = p + 2
        self._eq = p + 3

        # Total examples: 2 * p^2 (a, b, op)
        n_total = 2 * p * p
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(vocab_size=self.p + 4, seq_len=5)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        # Decode: flat_idx = op * p^2 + a * p + b
        op = flat_idx // (self.p * self.p)
        remainder = flat_idx % (self.p * self.p)
        a = remainder // self.p
        b = remainder % self.p

        if op == 0:
            result = (a + b) % self.p
            op_token = self._add
        else:
            result = (a * b) % self.p
            op_token = self._mul

        x = torch.tensor([self._bos, a, op_token, b, self._eq], dtype=torch.long)
        y = torch.tensor([-100, -100, -100, -100, result], dtype=torch.long)
        return x, y
