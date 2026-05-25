"""Structural prior vs. alternative attention regularizers.
"""

from __future__ import annotations

from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.runner import run_experiment


def run(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5000, save_dir: str | None = None) -> ExperimentResult:
    """Run regularizer comparison."""
    conditions = [
        Condition(
            name="weight_decay_only",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0, weight_decay=1.0),
            oracle=oracle,
        ),
        Condition(
            name="kl_prior",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=1.0, weight_decay=1.0),
            prior=oracle,
            oracle=oracle,
        ),
        Condition(
            name="entropy_minimization",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0, weight_decay=1.0, entropy_penalty=0.1),
            oracle=oracle,
        ),
        Condition(
            name="l1_sparsity",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0, weight_decay=1.0, l1_penalty=0.1),
            oracle=oracle,
        ),
    ]
    return run_experiment(
        f"regularizers_{task_name}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
