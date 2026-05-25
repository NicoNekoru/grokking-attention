"""Goldilocks zone: fixed QK norm shells with oracle prior.
"""

from __future__ import annotations

import torch

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import ExplainingAwayBoundCallback
from src.experiments.oracles import make_sparse_oracle
from src.experiments.runner import run_experiment


def run(
    task: str = "modular_addition",
    task_kwargs: dict | None = None,
    oracle: torch.Tensor | None = None,
    norms: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    seeds: tuple[int, ...] = (0,),
    epochs: int = 2000, save_dir: str | None = None) -> ExperimentResult:
    if task_kwargs is None:
        task_kwargs = {"p": 113, "train_frac": 0.3}
    if oracle is None:
        oracle = make_sparse_oracle(5, 4, [1, 3])

    conditions = []
    for r in norms:
        cfg = TrainConfig(
            epochs=epochs,
            weight_decay=0.0,  # Isolate norm effects from WD
            target_norm=r,     # Fixed norm projection
            lambda_prior=1.0,  # Apply Oracle prior to fix structural alignment
            log_every=10,
        )
        conditions.append(
            Condition(
                name=f"norm_{r:.1f}",
                task_name=task,
                task_kwargs=task_kwargs,
                train_config=cfg,
                prior=oracle,
                oracle=oracle,
                callbacks=[ExplainingAwayBoundCallback()],
            )
        )

    return run_experiment(
        "goldilocks_zone",
        conditions,
        seeds=seeds,
        model_config=ModelConfig(d_model=64, n_heads=4),
        verbose=True, save_dir=save_dir)


if __name__ == "__main__":
    run()
