"""Necessity: 2x2 factorial over {oracle, adversarial} x {weight decay on, off}.

Four conditions per task, 10 seeds each.  Report grokking epoch (or failure)
per cell.  Bootstrap CIs on grokking time.  Establishes independent necessity
of both correct structure AND weight decay for grokking.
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
    adversarial: Tensor,
    *,
    epochs: int = 5000,
    lambda_prior: float = 1.0,
) -> list[Condition]:
    """Build the 2x2 factorial conditions.

    Args:
        task_name: Registry key.
        task_kwargs: Forwarded to ``build_task()``.
        oracle: Oracle prior tensor.
        adversarial: Adversarial prior tensor.
        epochs: Training epochs per condition.
        lambda_prior: KL weight for prior conditions.
    """
    conditions: list[Condition] = []

    for prior_name, prior_tensor in [("oracle", oracle), ("adversarial", adversarial)]:
        for wd in [1.0, 0.0]:
            wd_label = "wd" if wd > 0 else "nowd"
            conditions.append(Condition(
                name=f"{prior_name}_{wd_label}",
                task_name=task_name,
                task_kwargs=task_kwargs,
                train_config=TrainConfig(
                    epochs=epochs,
                    weight_decay=wd,
                    lambda_prior=lambda_prior,
                ),
                prior=prior_tensor,
                oracle=oracle,  # always measure against oracle for comparability
            ))

    return conditions


def build_norm_matched_conditions(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    adversarial: Tensor,
    *,
    epochs: int = 5000,
    lambda_prior: float = 1.0,
    qk_penalty: float = 0.5,
) -> list[Condition]:
    """Build the 3x2 norm-matched conditions.

    Creates ``{baseline, oracle, adversarial}`` × ``{standard, norm-matched}``
    conditions.  All conditions use ``weight_decay=1.0``; only the QK penalty
    varies between groups.

    The norm-matched conditions apply a targeted L2 penalty on W_Q and W_K
    matrices to enforce similar attention weight norms across all prior types.
    This isolates structural alignment from weight-norm effects.

    Args:
        task_name: Registry key.
        task_kwargs: Forwarded to ``build_task()``.
        oracle: Oracle prior tensor.
        adversarial: Adversarial prior tensor.
        epochs: Training epochs per condition.
        lambda_prior: KL weight for prior conditions (baseline uses 0).
        qk_penalty: L2 penalty strength for norm-matched conditions.
    """
    conditions: list[Condition] = []

    prior_arms: list[tuple[str, Tensor | None, float]] = [
        ("baseline", None, 0.0),
        ("oracle", oracle, lambda_prior),
        ("adversarial", adversarial, lambda_prior),
    ]

    for prior_name, prior_tensor, lam in prior_arms:
        conditions.append(Condition(
            name=prior_name,
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                weight_decay=1.0,
                lambda_prior=lam,
            ),
            prior=prior_tensor,
            oracle=oracle,
        ))
        conditions.append(Condition(
            name=f"{prior_name}_nm",
            task_name=task_name,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                weight_decay=1.0,
                lambda_prior=lam,
                qk_penalty=qk_penalty,
            ),
            prior=prior_tensor,
            oracle=oracle,
        ))

    return conditions


def run(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    adversarial: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    epochs: int = 5000,
    lambda_prior: float = 1.0,
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run the necessity factorial for a single task.

    Example::

        from src.experiments.oracles import make_sparse_oracle, make_adversarial_oracle

        oracle = make_sparse_oracle(5, 4, [1, 3])
        adversarial = make_adversarial_oracle(5, 4, [1, 3])
        result = necessity.run(
            "modular_addition",
            {"p": 113, "num_operands": 2, "train_frac": 0.3},
            oracle, adversarial,
        )
    """
    conditions = build_conditions(
        task_name, task_kwargs, oracle, adversarial,
        epochs=epochs, lambda_prior=lambda_prior,
    )
    return run_experiment(
        name=f"necessity_{task_name}",
        conditions=conditions,
        seeds=seeds,
        save_dir=save_dir,
    )
