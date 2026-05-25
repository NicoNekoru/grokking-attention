"""Autoregressive grokking on sparse parity.

Running a standard causal transformer on the sparse parity task to observe
4-phase dynamics in a next-token prediction setup.
"""

from __future__ import annotations

from typing import Literal

import torch

from src.config import ModelConfig, TrainConfig
from src.datasets.k_sparse_parity import KSparseParityDataset
from src.experiments.config import Condition, ExperimentResult
from src.experiments.oracles import make_sparse_oracle
from src.experiments.runner import run_experiment


def make_parity_oracle(
    n: int,
    secret_positions: tuple[int, ...],
    *,
    mode: Literal["final", "causal_graph"] = "final",
) -> torch.Tensor:
    """Build an oracle prior for sparse parity.

    ``final`` matches the original experiment: only the final ``=`` query row
    has a prior. ``causal_graph`` fills every causal query row that has seen at
    least one secret bit, giving a full structural graph rather than a single
    row.  The latter is useful for autoregressive-style ablations where earlier
    positions should also learn routing.
    """
    seq_len = n + 2
    final_query = n + 1
    secret_seq_positions = [p + 1 for p in secret_positions]

    if mode == "final":
        return make_sparse_oracle(seq_len, final_query, secret_seq_positions)
    if mode != "causal_graph":
        raise ValueError(f"Unknown parity oracle mode: {mode}")

    prior = torch.zeros(seq_len, seq_len)
    for q in range(seq_len):
        visible_secret_positions = [pos for pos in secret_seq_positions if pos <= q]
        if not visible_secret_positions:
            continue
        prior[q, visible_secret_positions] = 1.0 / len(visible_secret_positions)
    return prior


def run(
    n: int = 20,
    k: int = 3,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    secret_seed: int | None = None,
    prior_mode: Literal["final", "causal_graph"] = "final",
    epochs: int = 5000, save_dir: str | None = None) -> ExperimentResult:
    """Run autoregressive grokking experiment."""
    if not seeds:
        raise ValueError("autoregressive requires at least one seed")
    task_name = "k_sparse_parity"
    # Fix secret positions so oracle is consistent across all seeds
    if secret_seed is None:
        secret_seed = seeds[0]
    temp_ds = KSparseParityDataset(n=n, k=k, seed=secret_seed)
    fixed_secret = tuple(temp_ds.secret_positions)
    task_kwargs = {"n": n, "k": k, "secret_positions": fixed_secret}

    oracle = make_parity_oracle(n, fixed_secret, mode=prior_mode)

    conditions = [
        Condition(
            name="autoregressive_baseline",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
        ),
        Condition(
            name="autoregressive_kl",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=1.0),
            prior=oracle,
            oracle=oracle,
        ),
    ]

    return run_experiment(
        f"autoregressive_parity_n{n}_k{k}" if prior_mode == "final" else f"autoregressive_parity_n{n}_k{k}_{prior_mode}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
