"""Modular addition dataset: a₁ + a₂ + … + aₙ ≡ r (mod p).

Sequence format: [BOS, a₁, +, a₂, (+, a₃, …), =]
Target format:   [-100, …, -100, r]  (only the last position is supervised)
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("modular_addition")
class ModularAdditionDataset(AbstractTask):
    """All p^num_operands examples of modular addition, split deterministically."""

    def __init__(
        self,
        *,
        p: int = 113,
        num_operands: int = 2,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.p = p
        self.num_operands = num_operands
        self.split = split
        self.train_frac = train_frac

        self._bos = p
        self._op = p + 1   # "+"
        self._eq = p + 2   # "="

        n_total = p**num_operands
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]


    def metadata(self) -> TaskMetadata:
        seq_len = 1 + 2 * self.num_operands  # BOS + (operand, operator)... - last_op + eq
        return TaskMetadata(
            vocab_size=self.p + 3,
            seq_len=seq_len,
        )


    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        operands = self._decode_flat_index(flat_idx)
        result = sum(operands) % self.p

        seq: list[int] = [self._bos]
        for i, val in enumerate(operands):
            seq.append(val)
            if i < len(operands) - 1:
                seq.append(self._op)
        seq.append(self._eq)

        x = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([-100] * (len(seq) - 1) + [result], dtype=torch.long)
        return x, y


    def _decode_flat_index(self, flat_idx: int) -> tuple[int, ...]:
        """Convert a flat index in ``[0, p^num_operands)`` to an operand tuple."""
        operands: list[int] = []
        remaining = flat_idx
        for _ in range(self.num_operands):
            operands.append(remaining % self.p)
            remaining //= self.p
        return tuple(reversed(operands))
