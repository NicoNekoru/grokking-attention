"""Optimizer robustness: batch size and AdamW beta sweeps.
"""

from __future__ import annotations

import math

from src.config import ModelConfig, TrainConfig
from src.datasets import build_task
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import WeightNormCallback
from src.experiments.runner import run_experiment


def _epochs_for_step_budget(
    *,
    dataset_len: int,
    batch_size: int,
    epochs: int,
    max_optimizer_steps: int | None,
) -> int:
    if max_optimizer_steps is None:
        return epochs
    steps_per_epoch = max(1, dataset_len // batch_size)
    return max(1, min(epochs, math.ceil(max_optimizer_steps / steps_per_epoch)))


def run(
    task: str = "modular_addition",
    task_kwargs: dict | None = None,
    seeds: tuple[int, ...] = (0,),
    epochs: int = 2000,
    save_dir: str | None = None,
    *,
    batch_sizes: tuple[int, ...] = (32, 128, 512),
    adam_betas_grid: tuple[tuple[float, float], ...] = (
        (0.0, 0.95), (0.0, 0.999), (0.9, 0.95), (0.9, 0.999),
    ),
    max_optimizer_steps: int | None = 2000,
) -> ExperimentResult:
    if task_kwargs is None:
        task_kwargs = {"p": 113, "train_frac": 0.3}
    if not seeds:
        raise ValueError("optimizer_robustness requires at least one seed")

    train_len = len(build_task(task, split="train", seed=seeds[0], **task_kwargs))
    conditions = []

    for bs in batch_sizes:
        kw = {**task_kwargs, "batch_size": bs}
        condition_epochs = _epochs_for_step_budget(
            dataset_len=train_len,
            batch_size=bs,
            epochs=epochs,
            max_optimizer_steps=max_optimizer_steps,
        )
        conditions.append(
            Condition(
                name=f"bs_{bs}",
                task_name=task,
                task_kwargs=kw,
                train_config=TrainConfig(
                    epochs=condition_epochs,
                    weight_decay=1.0,
                    log_every=max(1, condition_epochs // 50),
                    dataloader_workers=0,
                ),
                callbacks=[WeightNormCallback()],
            )
        )

    for beta1, beta2 in adam_betas_grid:
        conditions.append(
            Condition(
                name=f"beta_{beta1}_{beta2}",
                task_name=task,
                task_kwargs=task_kwargs,
                train_config=TrainConfig(
                    epochs=epochs,
                    weight_decay=1.0,
                    adam_betas=(beta1, beta2),
                    log_every=max(1, epochs // 50),
                    dataloader_workers=0,
                ),
                callbacks=[WeightNormCallback()],
            )
        )

    return run_experiment(
        "optimizer_robustness",
        conditions,
        seeds=seeds,
        model_config=ModelConfig(d_model=64, n_heads=4),
        verbose=True, save_dir=save_dir)


if __name__ == "__main__":
    run()
