"""Embedding geometry during grokking.

Tracks principal angles between informative and distractor subspaces and the
minimum pairwise distance among informative token embeddings.
"""

from __future__ import annotations

from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import EmbeddingGeometryCallback
from src.experiments.runner import run_experiment


def run(
    task_name: str,
    task_kwargs: dict,
    p: int,
    vocab_size: int,
    oracle: Tensor,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 5000, save_dir: str | None = None) -> ExperimentResult:
    """Run embedding geometry tracking."""
    informative = list(range(p))
    distractors = [i for i in range(vocab_size) if i not in informative]

    callback = EmbeddingGeometryCallback(informative, distractors)

    conditions = [
        Condition(
            name="embedding_dynamics",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
            callbacks=[callback],
        ),
        Condition(
            name="embedding_dynamics_kl",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=1.0),
            prior=oracle,
            oracle=oracle,
            callbacks=[callback],
        ),
    ]
    return run_experiment(
        f"embedding_dynamics_{task_name}",
        conditions,
        seeds,
        model_config=ModelConfig(d_model=64, n_heads=4), save_dir=save_dir)
