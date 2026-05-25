"""Temporal ordering: structural convergence precedes generalization.

Train baseline (no intervention) on each task.  Log per epoch: train/test
acc, per-layer per-head attention mass on oracle-relevant positions,
D_KL(oracle || attention) per layer, all weight norms.

Key plot: dual-axis showing D_KL drop vs test accuracy spike.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from src.config import TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.runner import run_experiment


def build_conditions(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    epochs: int = 5000,
) -> list[Condition]:
    """Build the single baseline condition for a task.

    Args:
        task_name: Registry key.
        task_kwargs: Forwarded to ``build_task()``.
        oracle: Oracle prior for metric callbacks (NOT used in training).
        epochs: Number of training epochs.

    Returns:
        A single-element list with the baseline condition.
    """
    return [Condition(
        name=f"baseline_{task_name}",
        task_name=task_name,
        task_kwargs=task_kwargs,
        train_config=TrainConfig(epochs=epochs, weight_decay=1.0),
        prior=None,  # baseline: no intervention
        oracle=oracle,  # for KL / attention mass callbacks
    )]


def run(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 5000,
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run the temporal ordering experiment for a single task.

    Example::

        from src.experiments.oracles import make_sparse_oracle

        oracle = make_sparse_oracle(seq_len=5, query_idx=4, key_positions=[1, 3])
        result = temporal.run(
            "modular_addition",
            {"p": 113, "num_operands": 2, "train_frac": 0.3},
            oracle,
            seeds=range(10),
        )
    """
    conditions = build_conditions(task_name, task_kwargs, oracle, epochs=epochs)
    return run_experiment(
        name=f"temporal_{task_name}",
        conditions=conditions,
        seeds=seeds,
        save_dir=save_dir,
    )
