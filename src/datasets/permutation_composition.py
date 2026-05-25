"""Permutation composition dataset: (sigma o tau)(i) = sigma[tau[i]] for sigma, tau in S_n.

Sequence format: [s1..sn, SEP, t1..tn, =] with supervision at the final position
on the first composition output r1 = (sigma o tau)(0).
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("permutation_composition")
class PermutationCompositionDataset(AbstractTask):
    """All (n!)^2 pairs of permutations, split deterministically."""

    def __init__(
        self,
        *,
        n: int = 5,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.n = n
        self.split = split
        self.train_frac = train_frac

        self._sep = n
        self._eq = n + 1

        self._all_perms = list(itertools.permutations(range(n)))
        n_factorial = math.factorial(n)
        n_total = n_factorial * n_factorial

        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=generator)
        split_idx = int(n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(vocab_size=self.n + 2, seq_len=2 * self.n + 2)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()
        n_fact = len(self._all_perms)
        sigma_idx = flat_idx // n_fact
        tau_idx = flat_idx % n_fact

        sigma = self._all_perms[sigma_idx]
        tau = self._all_perms[tau_idx]

        composition = tuple(sigma[tau[i]] for i in range(self.n))

        seq = [*list(sigma), self._sep, *list(tau), self._eq]

        x = torch.tensor(seq, dtype=torch.long)
        y = torch.full_like(x, -100)
        y[-1] = composition[0]

        return x, y
