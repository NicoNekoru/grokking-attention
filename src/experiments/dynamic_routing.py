"""Dynamic routing with variable-position operands and distractors.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import ExplainingAwayBoundCallback
from src.experiments.runner import run_experiment


def _make_dynamic_prior_factory(p: int) -> callable:
    """Return a dynamic prior function with the correct token IDs baked in.

    Token layout from VariablePositionAddition:
      0..p-1: numbers, p: BOS, p+1: EQ, p+2: ARG
    """
    arg_token_id = p + 2

    def make_dynamic_prior(epoch: int, x: Tensor | None) -> list[Tensor | None]:
        """Generates a sequence-dependent prior targeting ARG positions in x."""
        if x is None:
            return [None, None]

        B, T = x.shape
        arg_mask = x == arg_token_id
        informative_mask = torch.zeros_like(arg_mask, dtype=torch.bool)
        informative_mask[:, 1:] = arg_mask[:, :-1]
        counts = informative_mask.sum(dim=1).clamp_min(1).to(dtype=torch.float32)

        prior = torch.zeros((B, T, T), device=x.device)
        prior[:, T - 1, :] = informative_mask.to(dtype=torch.float32) / counts.unsqueeze(1)

        return [None, prior]

    return make_dynamic_prior


def run(
    p: int = 113,
    seq_len: int = 16,
    seeds: tuple[int, ...] = (0,),
    epochs: int = 2000, save_dir: str | None = None) -> ExperimentResult:
    task_kwargs = {"p": p, "seq_len": seq_len, "train_frac": 0.3}

    conditions = [
        Condition(
            name="baseline",
            task_name="variable_position_addition",
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                weight_decay=1.0,
                log_every=10,
                retain_attn_logits_grad=True,
            ),
            callbacks=[ExplainingAwayBoundCallback()],
        ),
        Condition(
            name="kl_acceleration",
            task_name="variable_position_addition",
            task_kwargs=task_kwargs,
            train_config=TrainConfig(
                epochs=epochs,
                weight_decay=1.0,
                lambda_prior=1.0,
                log_every=10,
                retain_attn_logits_grad=True,
            ),
            prior=_make_dynamic_prior_factory(p),
            callbacks=[ExplainingAwayBoundCallback()],
        ),
    ]

    return run_experiment(
        "dynamic_routing",
        conditions,
        seeds=seeds,
        model_config=ModelConfig(d_model=64, n_heads=4),
        verbose=True, save_dir=save_dir)


if __name__ == "__main__":
    run()
