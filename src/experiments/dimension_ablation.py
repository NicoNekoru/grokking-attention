"""Embedding dimension ablation across d_model values.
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
    dimensions: tuple[int, ...] = (16, 32, 64, 128),
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5000,
    save_dir: str | None = None,
) -> list[ExperimentResult]:
    """Run dimension ablation sweep."""
    results = []
    for d in dimensions:
        conditions = [
            Condition(
                name=f"d_model_{d}",
                task_name=task_name,
                task_kwargs=task_kwargs,
                train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
                oracle=oracle,
            ),
            Condition(
                name=f"d_model_{d}_kl",
                task_name=task_name,
                task_kwargs=task_kwargs,
                train_config=TrainConfig(epochs=epochs, lambda_prior=1.0),
                prior=oracle,
                oracle=oracle,
            ),
        ]
        res = run_experiment(
            f"dimension_ablation_d{d}_{task_name}",
            conditions,
            seeds,
            model_config=ModelConfig(d_model=d, n_heads=min(d // 4, 4) if d >= 4 else 1),
            save_dir=save_dir,
        )
        results.append(res)
    return results
