"""Decoupled training: frozen oracle attention with MLP-only phase 2.

Phase 1 aligns attention with a high ``lambda_prior``. Phase 2 freezes
attention and continues MLP/embedding training only.

The ``fully_coupled`` baseline is a single-phase standard run.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.experiments.config import Condition, ExperimentResult, RunResult
from src.experiments.runner import (
    _build_callbacks,
    _run_single_seed,
    build_loaders_and_model,
)
from src.train import train


def _train_frozen_seed(
    name: str,
    cond: Condition,
    seed: int,
    oracle: Tensor,
    *,
    model_config: ModelConfig,
    alignment_epochs: int,
    total_epochs: int,
    ckpt_dir: str | None,
    verbose: bool,
) -> RunResult:
    """Two-phase per-seed training for the frozen-oracle condition."""
    if verbose:
        print(f"[{name}] {cond.name} | seed={seed}  (phase 1 → align, phase 2 → frozen)")

    model, train_loader, test_loader, _ = build_loaders_and_model(
        cond, seed, model_config,
    )

    phase1_cfg = TrainConfig(
        epochs=alignment_epochs,
        lambda_prior=10.0,
        weight_decay=1.0,
        seed=seed,
    )
    phase1 = train(model, train_loader, test_loader, phase1_cfg, prior=oracle)

    aligned = phase1.model
    for block in [aligned.block1, aligned.block2]:  # type: ignore[attr-defined]
        for param in block.attn.parameters():
            param.requires_grad = False

    phase2_cfg = TrainConfig(
        epochs=total_epochs - alignment_epochs,
        lambda_prior=0.0,
        weight_decay=1.0,
        seed=seed,
    )
    callbacks = _build_callbacks(cond)
    phase2 = train(
        aligned, train_loader, test_loader, phase2_cfg, callbacks=callbacks,
    )

    # Stitch histories: phase 1 epochs first, phase 2 epochs offset by alignment_epochs
    merged: dict[str, list] = {}
    for key in phase2.history:
        p1_vals = list(phase1.history.get(key, []))
        p2_vals = list(phase2.history[key])
        if key == "epoch":
            p2_vals = [e + alignment_epochs for e in p2_vals]
        merged[key] = p1_vals + p2_vals

    if ckpt_dir is not None:
        ckpt_path = os.path.join(ckpt_dir, f"{cond.name}_seed{seed}.pt")
        torch.save(phase2.model.state_dict(), ckpt_path)
        if verbose:
            print(f"  Saved checkpoint {ckpt_path}")

    # Phase 2 starts post-alignment, so memorization/grokking epochs are within
    # phase 2's frame.  Offset to the merged-history frame for plot consistency.
    def _offset(ep: int) -> int:
        return ep + alignment_epochs if ep >= 0 else -1

    return RunResult(
        seed=seed,
        memorization_epoch=_offset(phase2.memorization_epoch),
        grokking_epoch=_offset(phase2.grokking_epoch),
        history=merged,
    )


def run(
    task_name: str,
    task_kwargs: dict,
    oracle: Tensor,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 5000,
    alignment_epochs: int = 200,
    save_dir: str | None = None,
    verbose: bool = True,
) -> ExperimentResult:
    """Run decoupled training experiment.

    Two conditions:
      - ``fully_coupled``: standard baseline (single phase) via the runner.
      - ``attention_frozen_oracle``: phase 1 aligns attention with high
        ``lambda_prior``; phase 2 freezes attention and trains MLP/embeds.

    Both conditions share the same model config, dataset, and seed schedule.
    Results are saved incrementally after each seed completes so a partial
    run still yields a usable ``results.pt``.
    """
    name = f"decoupled_{task_name}"
    model_config = ModelConfig(d_model=64, n_heads=4)

    baseline_cond = Condition(
        name="fully_coupled",
        task_name=task_name,
        task_kwargs=task_kwargs,
        train_config=TrainConfig(epochs=epochs, lambda_prior=0.0, weight_decay=1.0),
        oracle=oracle,
    )
    frozen_cond = Condition(
        name="attention_frozen_oracle",
        task_name=task_name,
        task_kwargs=task_kwargs,
        # Train-config epochs here only governs the phase-2 (frozen) sub-run;
        # phase 1 always runs ``alignment_epochs``.
        train_config=TrainConfig(
            epochs=epochs - alignment_epochs,
            lambda_prior=0.0,
            weight_decay=1.0,
        ),
        oracle=oracle,
    )

    result = ExperimentResult(name=name, conditions=[baseline_cond, frozen_cond])
    result.runs[baseline_cond.name] = []
    result.runs[frozen_cond.name] = []

    ckpt_dir: str | None = None
    if save_dir is not None:
        ckpt_dir = os.path.join(save_dir, name)
        os.makedirs(ckpt_dir, exist_ok=True)

    def _save_incremental() -> None:
        if ckpt_dir is not None:
            result.save(os.path.join(ckpt_dir, "results.pt"))

    for seed in seeds:
        _, run_result = _run_single_seed(
            name, baseline_cond, seed, model_config, verbose, ckpt_dir,
        )
        result.runs[baseline_cond.name].append(run_result)
        _save_incremental()

    for seed in seeds:
        run_result = _train_frozen_seed(
            name, frozen_cond, seed, oracle,
            model_config=model_config,
            alignment_epochs=alignment_epochs,
            total_epochs=epochs,
            ckpt_dir=ckpt_dir,
            verbose=verbose,
        )
        result.runs[frozen_cond.name].append(run_result)
        _save_incremental()

    if ckpt_dir is not None and verbose:
        print(f"  Final decoupled results.pt at {Path(ckpt_dir) / 'results.pt'}")
    return result
