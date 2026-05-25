"""k-Sparse parity dataset.

Given n binary input tokens and a secret subset S of size k, predict the
XOR of the bits at positions in S.

Sequence format: [BOS, x_1, x_2, ..., x_n, =]
Target format:   [-100, ..., -100, parity]  (only last position supervised)

Vocab: {0, 1, BOS(=2), =(=3)} -> 4 tokens.
Total examples: 2^n.  For n=20: ~1M.  Subsampled for tractability.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.datasets import register_task
from src.datasets.base import AbstractTask, TaskMetadata


@register_task("k_sparse_parity")
class KSparseParityDataset(AbstractTask):
    """k-sparse parity with a fixed secret subset S."""

    def __init__(
        self,
        *,
        n: int = 20,
        k: int = 3,
        secret_positions: tuple[int, ...] | None = None,
        max_examples: int = 30000,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.n = n
        self.k = k
        self.split = split
        self.train_frac = train_frac
        self.max_examples = max_examples

        # Fixed secret subset S
        gen = torch.Generator().manual_seed(seed)
        if secret_positions is not None:
            self._secret = list(secret_positions)
            assert len(self._secret) == k
        else:
            self._secret = torch.randperm(n, generator=gen)[:k].sort().values.tolist()

        # Tokens: 0 (bit-0), 1 (bit-1), 2 (BOS), 3 (=)
        self._bos = 2
        self._eq = 3

        # Generate or subsample examples
        n_total = 2**n
        if n_total <= max_examples:
            # Small enough to enumerate all
            perm = torch.randperm(n_total, generator=gen)
            self._n_total = n_total
        else:
            # Subsample
            perm = torch.randperm(n_total, generator=gen)[:max_examples]
            self._n_total = max_examples

        split_idx = int(self._n_total * train_frac)
        self._indices = perm[:split_idx] if split == "train" else perm[split_idx:]

    @property
    def secret_positions(self) -> list[int]:
        """The secret subset S (0-indexed positions in the bit string)."""
        return list(self._secret)

    def metadata(self) -> TaskMetadata:
        return TaskMetadata(vocab_size=4, seq_len=self.n + 2)  # BOS + n bits + =

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        flat_idx = self._indices[idx].item()

        # Decode flat_idx to n-bit binary string
        bits = [(flat_idx >> i) & 1 for i in range(self.n)]

        # Compute parity over secret positions
        parity = 0
        for pos in self._secret:
            parity ^= bits[pos]

        # Sequence: [BOS, bit_0, bit_1, ..., bit_{n-1}, =]
        seq = [self._bos, *bits, self._eq]

        x = torch.tensor(seq, dtype=torch.long)
        y = torch.tensor([-100] * (self.n + 1) + [parity], dtype=torch.long)
        return x, y
