"""Oracle and prior construction utilities.

These are *experiment-level* constructs -- they encode structural knowledge
about a task for the purpose of injection or measurement.  They are NOT
part of the task/dataset definition.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.model import Transformer


def make_sparse_oracle(
    seq_len: int,
    query_idx: int,
    key_positions: Sequence[int],
) -> Tensor:
    """Build a prior that is uniform over ``key_positions`` at ``query_idx``.

    All other rows are zero (no opinion about other query positions).

    Args:
        seq_len: Total sequence length.
        query_idx: Which query position gets the prior.
        key_positions: Which key positions the query should attend to.

    Returns:
        Tensor of shape ``[seq_len, seq_len]`` with one active row.
    """
    prior = torch.zeros(seq_len, seq_len)
    for k in key_positions:
        prior[query_idx, k] = 1.0 / len(key_positions)
    return prior


def make_adversarial_oracle(
    seq_len: int,
    query_idx: int,
    correct_positions: Sequence[int],
) -> Tensor:
    """Build a prior that is uniform over all positions EXCEPT the correct ones.

    This is the adversarial counterpart of :func:`make_sparse_oracle`.

    Args:
        seq_len: Total sequence length.
        query_idx: Which query position gets the prior.
        correct_positions: Positions to EXCLUDE from the prior.

    Returns:
        Tensor of shape ``[seq_len, seq_len]`` with one active row.
    """
    wrong = [i for i in range(seq_len) if i not in correct_positions and i != query_idx]
    if not wrong:
        return torch.zeros(seq_len, seq_len)
    return make_sparse_oracle(seq_len, query_idx, wrong)


def extract_attention_prior(
    model: Transformer,
    data_loader: DataLoader,  # type: ignore[type-arg]
    device: torch.device,
    layer_idx: int = -1,
) -> Tensor:
    """Extract the mean attention pattern from a trained model.

    Runs the model on all batches in ``data_loader``, averages the attention
    weights at the given layer (across batch and heads), and returns a
    ``[T, T]`` distribution.

    This is the empirical prior used in transfer experiments: train a source
    model to convergence, extract its learned attention structure, and inject
    it into a fresh target model.

    Args:
        model: A trained transformer.
        data_loader: Data to compute attention over.
        device: Device to run inference on.
        layer_idx: Which layer's attention to extract (default: last).

    Returns:
        Tensor of shape ``[T, T]`` -- averaged attention distribution.
    """
    model.eval()
    total_attn: Tensor | None = None
    n_batches = 0
    with torch.no_grad():
        for x, _ in data_loader:
            out = model(x.to(device))
            # Average over batch and heads: [T, T]
            attn = out.attn_weights[layer_idx].mean(dim=(0, 1))
            total_attn = attn if total_attn is None else total_attn + attn
            n_batches += 1
    assert total_attn is not None, "data_loader was empty"
    return total_attn / n_batches
