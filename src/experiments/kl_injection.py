"""KL injection experiments: lambda sweep, annealing, partial oracle, late start.

  Lambda sweep:   Sweep lambda_prior to observe scaling laws.

  Annealing:      Full oracle for first N epochs, then remove.
                  Tests whether a brief early nudge past the explaining-away
                  plateau is sufficient for self-sustaining convergence.

  Partial oracle: Prior correct for only a subset of informative positions.
                  Tests per-position necessity of structural alignment.

  Late injection: No prior for first N epochs, then activate full oracle.
                  Mirror of annealing -- tests whether KL intervention can
                  rescue a model already trapped in the explaining-away plateau.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from torch import Tensor

from src.config import TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.oracles import make_sparse_oracle
from src.experiments.runner import run_experiment
from src.train import _normalize_prior

class AnnealingSchedule:
    """Prior is active for epochs < cutoff, then removed."""

    def __init__(self, static_prior: list[Tensor | None], cutoff_epoch: int) -> None:
        self.static_prior = static_prior
        self.cutoff_epoch = cutoff_epoch
        self.off_prior = [None] * len(static_prior)

    def __call__(self, epoch: int) -> list[Tensor | None]:
        return self.static_prior if epoch < self.cutoff_epoch else self.off_prior


def make_annealing_schedule(
    prior: Tensor | list[Tensor | None],
    cutoff_epoch: int,
) -> Callable[[int], list[Tensor | None]]:
    """Create a prior schedule that removes the prior after ``cutoff_epoch``.

    Args:
        prior: The prior to use during the active phase.
        cutoff_epoch: Last epoch (exclusive) where the prior is applied.

    Returns:
        A callable ``(epoch) -> list[Tensor | None]`` for the ``prior``
        argument of :func:`train`.
    """
    normalized = _normalize_prior(prior)
    static = normalized(0) if callable(normalized) else normalized
    return AnnealingSchedule(static, cutoff_epoch)


class LateStartSchedule:
    """Prior is inactive for epochs < start_epoch, then activated."""

    def __init__(self, static_prior: list[Tensor | None], start_epoch: int) -> None:
        self.static_prior = static_prior
        self.start_epoch = start_epoch
        self.off_prior = [None] * len(static_prior)

    def __call__(self, epoch: int) -> list[Tensor | None]:
        return self.off_prior if epoch < self.start_epoch else self.static_prior


def make_late_start_schedule(
    prior: Tensor | list[Tensor | None],
    start_epoch: int,
) -> Callable[[int], list[Tensor | None]]:
    """Create a prior schedule that activates the prior at ``start_epoch``.

    Args:
        prior: The prior to use once the active phase begins.
        start_epoch: First epoch (inclusive) where the prior is applied.

    Returns:
        A callable ``(epoch) -> list[Tensor | None]`` for the ``prior``
        argument of :func:`train`.
    """
    normalized = _normalize_prior(prior)
    static = normalized(0) if callable(normalized) else normalized
    return LateStartSchedule(static, start_epoch)


def build_partial_oracle(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    seq_len: int,
    query_idx: int,
    operand_positions: Sequence[int],
    *,
    lambda_prior: float = 1.0,
    epochs: int = 5000,
) -> list[Condition]:
    """Build conditions for partial oracle (one operand at a time).

    Creates one condition per operand position, using a prior that only
    has mass on that single operand.
    """
    conditions = [
        Condition(
            name="full_oracle",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=oracle,
            oracle=oracle,
        ),
    ]
    for pos in operand_positions:
        partial = make_sparse_oracle(seq_len, query_idx, [pos])
        conditions.append(Condition(
            name=f"partial_pos{pos}",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=partial,
            oracle=oracle,
        ))
    return conditions


def build_annealing_sweep(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    cutoffs: Sequence[int] = (50, 100, 200, 500, 1000, 2000),
    lambda_prior: float = 1.0,
    epochs: int = 5000,
) -> list[Condition]:
    """Build conditions for annealing experiments."""
    conditions = [
        Condition(
            name="baseline",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
        ),
        Condition(
            name="always_on",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=oracle,
            oracle=oracle,
        ),
    ]
    for cutoff in cutoffs:
        schedule = make_annealing_schedule(oracle, cutoff)
        conditions.append(Condition(
            name=f"anneal_{cutoff}",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=schedule,
            oracle=oracle,
        ))
    return conditions


def build_late_start_sweep(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    start_epochs: Sequence[int] = (500, 1000, 2000, 3000, 5000),
    lambda_prior: float = 1.0,
    epochs: int = 10000,
) -> list[Condition]:
    """Build conditions for late-start (reverse annealing) experiments.

    For each ``start_epoch``, the model trains as baseline until that epoch,
    then the oracle KL prior is activated for the remainder of training.
    This tests the late-intervention prediction from Section 6.3 of the paper.
    """
    conditions = [
        Condition(
            name="baseline",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            oracle=oracle,
        ),
        Condition(
            name="always_on",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=oracle,
            oracle=oracle,
        ),
    ]
    for start in start_epochs:
        schedule = make_late_start_schedule(oracle, start)
        conditions.append(Condition(
            name=f"late_{start}",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lambda_prior),
            prior=schedule,
            oracle=oracle,
        ))
    return conditions


def run_partial_oracle(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    seq_len: int,
    query_idx: int,
    operand_positions: Sequence[int],
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 5000,
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run partial oracle experiment."""
    conditions = build_partial_oracle(
        task_name, task_kwargs, oracle, seq_len, query_idx, operand_positions,
        epochs=epochs,
    )
    return run_experiment(f"partial_oracle_{task_name}", conditions, seeds, save_dir=save_dir)


def run_annealing(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 5000,
    cutoffs: Sequence[int] = (50, 100, 200, 500, 1000, 2000),
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run annealing sweep experiment."""
    conditions = build_annealing_sweep(task_name, task_kwargs, oracle, epochs=epochs, cutoffs=cutoffs)
    return run_experiment(f"annealing_{task_name}", conditions, seeds, save_dir=save_dir)


def run_late_start(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 10000,
    start_epochs: Sequence[int] = (500, 1000, 2000, 3000, 5000),
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run late-start (reverse annealing) experiment."""
    conditions = build_late_start_sweep(
        task_name, task_kwargs, oracle, epochs=epochs, start_epochs=start_epochs,
    )
    return run_experiment(f"late_start_{task_name}", conditions, seeds, save_dir=save_dir)


def build_lambda_sweep(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    lambdas: Sequence[float] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0),
    epochs: int = 5000,
) -> list[Condition]:
    """Build conditions for lambda sweep."""
    conditions = [
        Condition(
            name="baseline",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=0.0),
            prior=None,
            oracle=oracle,
        ),
    ]
    for lam in lambdas:
        conditions.append(Condition(
            name=f"lambda_{lam}",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, lambda_prior=lam),
            prior=oracle,
            oracle=oracle,
        ))
    return conditions


def run_lambda_sweep(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 5000,
    lambdas: Sequence[float] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0),
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run the lambda-prior sweep."""
    conditions = build_lambda_sweep(task_name, task_kwargs, oracle, epochs=epochs, lambdas=lambdas)
    return run_experiment(f"lambda_sweep_{task_name}", conditions, seeds, save_dir=save_dir)
