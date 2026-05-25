"""Modular addition with randomized operand positions marked by <ARG> tokens.

Format: [BOS, N, ARG, a, N, N, ARG, b, N, =]
Target: (a + b) mod p
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("variable_position_addition")
class VariablePositionAddition(AbstractTask):
    """Modular addition with variable operand positions."""

    def __init__(
        self,
        *,
        p: int = 113,
        seq_len: int = 16,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.p = p
        self.seq_len = seq_len
        self.split = split
        self.train_frac = train_frac

        # Tokens: 0..p-1 (numbers), p (BOS), p+1 (=), p+2 (ARG), p+3..p+12 (noise)
        self._bos = p
        self._eq = p + 1
        self._arg = p + 2
        self._noise_start = p + 3
        self._n_noise_types = 10

        n_total = p * p
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(
            vocab_size=self.p + 3 + self._n_noise_types,
            seq_len=self.seq_len,
        )

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        a = flat_idx // self.p
        b = flat_idx % self.p
        result = (a + b) % self.p

        # sequence length: BOS + seq_len-2 (middle) + =
        # We need to place: ARG, a, ARG, b
        # Total tokens needed: 4
        # Available slots (excluding BOS and =): self.seq_len - 2
        n_slots = self.seq_len - 2
        if n_slots < 4:
            raise ValueError(f"seq_len {self.seq_len} is too short for variable position task (min 6)")

        # Deterministic per-example RNG for reproducibility
        gen = torch.Generator().manual_seed(flat_idx)

        # Randomly pick 2 non-adjacent positions for ARG tokens
        p1 = torch.randint(0, n_slots - 3, (1,), generator=gen).item()
        p2 = torch.randint(p1 + 2, n_slots - 1, (1,), generator=gen).item()

        # Fill with noise
        seq = [torch.randint(self._noise_start, self._noise_start + self._n_noise_types, (1,), generator=gen).item() for _ in range(n_slots)]
        seq[p1] = self._arg
        seq[p1 + 1] = a
        seq[p2] = self._arg
        seq[p2 + 1] = b

        full_seq = [self._bos] + seq + [self._eq]
        x = torch.tensor(full_seq, dtype=torch.long)
        y = torch.tensor([-100] * (len(full_seq) - 1) + [result], dtype=torch.long)
        return x, y
