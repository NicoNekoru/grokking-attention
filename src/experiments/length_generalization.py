"""Length generalization: train on short sequences, test on longer ones.
"""

from __future__ import annotations

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.runner import run_experiment


def run(
    p: int = 113,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 2000, save_dir: str | None = None) -> ExperimentResult:
    """Run length generalization experiment."""
    task_name = "modular_addition_distractors"
    task_kwargs = {
        "p": p,
        "num_distractors": 2,
        "test_tasks": {
            "T10": {"num_distractors": 6},
            "T20": {"num_distractors": 16},
            "T50": {"num_distractors": 46},
        }
    }

    from src.experiments.oracles import make_sparse_oracle
    oracle = make_sparse_oracle(6, 5, [1, 2])

    conditions = [
        Condition(
            name="baseline_distractors",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
        ),
        Condition(
            name="kl_accelerated_distractors",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=1.0),
            prior=oracle,
            oracle=oracle,
        ),
    ]

    return run_experiment(
        f"length_generalization_{p}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
