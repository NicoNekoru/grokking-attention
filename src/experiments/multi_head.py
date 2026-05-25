"""Multi-head attention mass during grokking.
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
    query_idx: int,
    informative_positions: list[int],
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5000, save_dir: str | None = None) -> ExperimentResult:
    """Run multi-head validation experiment."""
    _ = (query_idx, informative_positions)

    conditions = [
        Condition(
            name="multi_head_baseline",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
        ),
        Condition(
            name="multi_head_kl",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=1.0),
            prior=oracle,
            oracle=oracle,
        ),
    ]
    return run_experiment(
        f"multi_head_{task_name}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
