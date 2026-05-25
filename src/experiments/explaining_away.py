"""Explaining-away bound validation.

Tracks empirical attention gradient norm against the theoretical upper bound
from Lemma 5.1.
"""

from __future__ import annotations

from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import ExplainingAwayBoundCallback
from src.experiments.runner import run_experiment


def run(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5000, save_dir: str | None = None) -> ExperimentResult:
    """Run explaining-away bound validation."""
    conditions = [
        Condition(
            name="bound_validation",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                lambda_prior=0.0, # baseline
                retain_attn_logits_grad=True,
            ),
            oracle=oracle,
            callbacks=[ExplainingAwayBoundCallback()],
        ),
        Condition(
            name="bound_validation_kl",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                lambda_prior=1.0, # with KL nudge
                retain_attn_logits_grad=True,
            ),
            prior=oracle,
            oracle=oracle,
            callbacks=[ExplainingAwayBoundCallback()],
        ),
    ]
    return run_experiment(
        f"explaining_away_{task_name}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
