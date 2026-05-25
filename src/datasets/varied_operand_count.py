"""Varied operand-count dataset: mix of 2-op and 3-op modular addition, padded.

All sequences are padded to length 7 (the 3-op length).

2-op: [BOS, a, +, b, PAD, PAD, =]   -> predict (a+b) mod p
3-op: [BOS, a, +, b, +, c, =]       -> predict (a+b+c) mod p

The oracle is input-dependent: attend to 2 or 3 operand positions.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("varied_operand_count")
class VariedOperandCountDataset(AbstractTask):
    """50/50 mix of 2-op and 3-op addition, padded to uniform length."""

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

        # Tokens: 0..p-1 (numbers), p (BOS), p+1 (+), p+2 (=), p+3 (PAD)
        self._bos = p
        self._add = p + 1
        self._eq = p + 2
        self._pad = p + 3

        # Total: p^2 (2-op) + p^3 (3-op)
        self._n_2op = p * p
        self._n_3op = p * p * p
        n_total = self._n_2op + self._n_3op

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

        if flat_idx < self._n_2op:
            # 2-operand: a + b mod p, padded
            a = flat_idx // self.p
            b = flat_idx % self.p
            result = (a + b) % self.p
            seq = [self._bos, a, self._add, b, self._pad, self._pad, self._eq]
        else:
            # 3-operand: a + b + c mod p
            rem = flat_idx - self._n_2op
            a = rem // (self.p * self.p)
            bc = rem % (self.p * self.p)
            b = bc // self.p
            c = bc % self.p
            result = (a + b + c) % self.p
            seq = [self._bos, a, self._add, b, self._add, c, self._eq]

        x = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([-100] * 6 + [result], dtype=torch.long)
        return x, y
