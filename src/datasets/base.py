"""Abstract base class and metadata for task datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch.utils.data import Dataset


@dataclass(frozen=True)
class TaskMetadata:
    """Minimal structural metadata describing a task's sequence format.

    This tells the training loop only what it needs to construct the model:
    vocabulary size and sequence length.  Everything else -- which positions
    are supervised, what the prior should look like -- is encoded in the
    data itself (via ``ignore_index=-100`` in the labels) or supplied
    externally as a prior tensor.
    """

    vocab_size: int
    seq_len: int  # total input sequence length (including special tokens)


class AbstractTask(ABC, Dataset):  # type: ignore[type-arg]
    """Base class for all grokking task datasets.

    Subclasses must implement:
      - ``metadata`` -- returns a :class:`TaskMetadata` describing the format.
      - ``__len__`` and ``__getitem__`` -- standard PyTorch Dataset interface.
    """

    @abstractmethod
    def metadata(self) -> TaskMetadata:
        """Return structural metadata for this task."""
        ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> tuple:
        """Return ``(x, y)`` tensors for the given index."""
        ...
