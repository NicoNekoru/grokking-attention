"""Utility functions for device resolution, reproducibility, and diagnostics."""

from __future__ import annotations

import os
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a device string to a concrete ``torch.device``.

    ``"auto"`` picks the best available accelerator: cuda > mps > cpu.
    """
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_torch_runtime(device: torch.device) -> None:
    """Apply runtime knobs tuned for accelerator execution."""
    torch.set_float32_matmul_precision("high")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True


def in_notebook_runtime() -> bool:
    """Return whether execution appears to be inside Jupyter/Colab."""
    return "ipykernel" in sys.modules or "google.colab" in sys.modules


def infer_dataloader_workers(
    device: torch.device,
    dataset_len: int,
    configured_workers: int | None = None,
) -> int:
    """Choose a conservative worker count for the current runtime."""
    if configured_workers is not None:
        return max(0, configured_workers)

    if in_notebook_runtime():
        return 0

    cpu_count = os.cpu_count() or 1
    if cpu_count <= 2 or dataset_len < 512:
        return 0

    if device.type in ("cuda", "mps"):
        return min(4, cpu_count - 1)
    if device.type == "cpu" and dataset_len >= 2048:
        return min(2, cpu_count - 1)
    return 0


def make_dataloader(
    dataset: Dataset,  # type: ignore[type-arg]
    *,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    device: torch.device,
    configured_workers: int | None = None,
) -> DataLoader:  # type: ignore[type-arg]
    """Build a DataLoader with device-aware defaults."""
    dataset_len = len(dataset)
    if configured_workers is None and batch_size >= dataset_len:
        # Full-batch grokking runs dominate this repo. Spawning workers to
        # produce one batch usually costs more than it saves.
        num_workers = 0
    else:
        num_workers = infer_dataloader_workers(device, dataset_len, configured_workers)
    notebook_runtime = in_notebook_runtime()

    kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda" and not notebook_runtime,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4

    return DataLoader(dataset, **kwargs)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across torch backends."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
