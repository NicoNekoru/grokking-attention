"""Experiment runner: sweeps conditions across seeds."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import multiprocessing
import os
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import DataLoader  # noqa: F401  (used in type hint string)

from src.config import ModelConfig
from src.datasets import build_task
from src.experiments.config import Condition, ExperimentResult, RunResult
from src.experiments.metrics import (
    AttentionGradientNormCallback,
    AttentionKLCallback,
    AttentionMassCallback,
    WeightNormCallback,
)
from src.model import Transformer
from src.train import train
from src.utils import make_dataloader, resolve_device, set_seed


def run_experiment(
    name: str,
    conditions: Sequence[Condition],
    seeds: Sequence[int] = tuple(range(10)),
    *,
    model_config: ModelConfig | None = None,
    verbose: bool = True,
    max_workers: int = 1,
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run all conditions x seeds and collect results.

    Args:
        name: Human-readable experiment name.
        conditions: List of experimental conditions to sweep.
        seeds: Seeds to run per condition.
        model_config: Shared model architecture config. Defaults to ``ModelConfig()``.
        verbose: Whether to print progress.
        max_workers: Multi-processing concurrency. If 1, runs serially.
        save_dir: If provided, save each model's ``state_dict()`` as
            ``{save_dir}/{name}/{cond_name}_seed{seed}.pt``.

    Returns:
        :class:`ExperimentResult` with all runs indexed by condition name.
    """
    if model_config is None:
        model_config = ModelConfig()

    if max_workers > 1:
        devices = {resolve_device(cond.train_config.device).type for cond in conditions}
        if devices & {"cuda", "mps"}:
            if verbose:
                print("Using max_workers=1 on accelerator device to avoid process contention.")
            max_workers = 1

    ckpt_dir: str | None = None
    if save_dir is not None:
        ckpt_dir = os.path.join(save_dir, name)
        os.makedirs(ckpt_dir, exist_ok=True)

    result = ExperimentResult(name=name, conditions=list(conditions))
    for cond in conditions:
        result.runs[cond.name] = []

    jobs = []
    for cond in conditions:
        for seed in seeds:
            jobs.append((name, cond, seed, model_config, verbose, ckpt_dir))

    if max_workers <= 1:
        for job in jobs:
            c_name, run_res = _run_single_seed(*job)
            result.runs[c_name].append(run_res)

            if ckpt_dir is not None:
                result.save(os.path.join(ckpt_dir, "results.pt"))
    else:
        ctx = multiprocessing.get_context("spawn")
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
                futures = [executor.submit(_run_single_seed, *j) for j in jobs]
                for i, future in enumerate(concurrent.futures.as_completed(futures)):
                    c_name, run_res = future.result()
                    result.runs[c_name].append(run_res)

                    if verbose:
                        print(f"Completed {i+1}/{len(futures)} | {c_name} seed {run_res.seed}")

                    if ckpt_dir is not None:
                        result.save(os.path.join(ckpt_dir, "results.pt"))
        except (OSError, PermissionError) as exc:
            if verbose:
                print(f"Process pool unavailable ({exc}); falling back to serial execution.")
            for job in jobs:
                c_name, run_res = _run_single_seed(*job)
                result.runs[c_name].append(run_res)
                if ckpt_dir is not None:
                    result.save(os.path.join(ckpt_dir, "results.pt"))

    # ProcessPoolExecutor.as_completed returns out of order. Restore seed order.
    for c_name in result.runs:
        result.runs[c_name].sort(key=lambda r: r.seed)

    if ckpt_dir is not None:
        result.save(os.path.join(ckpt_dir, "results.pt"))
        if verbose:
            print(f"  Final results.pt saved to {ckpt_dir}")

    return result


def build_loaders_and_model(
    cond: Condition,
    seed: int,
    model_config: ModelConfig,
) -> tuple[Transformer, "DataLoader | dict[str, DataLoader]", "DataLoader | dict[str, DataLoader]", Any]:
    """Build dataloaders and a fresh model for a (condition, seed) pair.

    Extracted so other experiments (e.g. ``decoupled``) can reuse the
    standard setup instead of duplicating it.
    """
    cfg = dataclasses.replace(cond.train_config, seed=seed)
    device = resolve_device(cfg.device)

    _runner_only = {"test_tasks", "batch_size", "test_batch_size"}
    ds_kwargs = {k: v for k, v in cond.task_kwargs.items() if k not in _runner_only}
    train_ds = build_task(cond.task_name, split="train", seed=seed, **ds_kwargs)
    test_ds = build_task(cond.task_name, split="test", seed=seed, **ds_kwargs)
    meta = train_ds.metadata()

    batch_size = cond.task_kwargs.get("batch_size") or len(train_ds)
    test_batch_size = cond.task_kwargs.get("test_batch_size") or len(test_ds)
    train_loader = make_dataloader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        device=device, configured_workers=cfg.dataloader_workers,
    )
    test_loader = make_dataloader(
        test_ds, batch_size=test_batch_size, shuffle=False, drop_last=False,
        device=device, configured_workers=cfg.dataloader_workers,
    )

    test_tasks = cond.task_kwargs.get("test_tasks")
    if test_tasks:
        test_loader_dict = {"test": test_loader}
        for t_name, t_kwargs in test_tasks.items():
            full_kwargs = {**ds_kwargs, **t_kwargs}
            t_ds = build_task(cond.task_name, split="test", seed=seed, **full_kwargs)
            test_loader_dict[t_name] = make_dataloader(
                t_ds,
                batch_size=cond.task_kwargs.get("test_batch_size") or len(t_ds),
                shuffle=False, drop_last=False, device=device,
                configured_workers=cfg.dataloader_workers,
            )
        test_loader = test_loader_dict

    set_seed(seed)
    max_len = meta.seq_len
    if test_tasks:
        for t_kwargs in test_tasks.values():
            if cond.task_name == "modular_addition_distractors":
                t_len = 4 + t_kwargs.get("num_distractors", 0)
                max_len = max(max_len, t_len)

    model = Transformer(
        vocab_size=meta.vocab_size, max_seq_len=max_len, cfg=model_config,
    )
    return model, train_loader, test_loader, meta


def _run_single_seed(
    name: str,
    cond: Condition,
    seed: int,
    model_config: ModelConfig,
    verbose: bool = True,
    ckpt_dir: str | None = None,
) -> tuple[str, RunResult]:
    if verbose:
        print(f"[{name}] {cond.name} | seed={seed}")

    cfg = dataclasses.replace(cond.train_config, seed=seed)
    model, train_loader, test_loader, _ = build_loaders_and_model(
        cond, seed, model_config,
    )

    callbacks = _build_callbacks(cond)

    train_result = train(
        model,
        train_loader,
        test_loader,
        cfg,
        prior=cond.prior,
        callbacks=callbacks,
    )

    if ckpt_dir is not None:
        ckpt_path = os.path.join(ckpt_dir, f"{cond.name}_seed{seed}.pt")
        torch.save(train_result.model.state_dict(), ckpt_path)
        if verbose:
            print(f"  Saved checkpoint {ckpt_path}")

    run_result = RunResult(
        seed=seed,
        memorization_epoch=train_result.memorization_epoch,
        grokking_epoch=train_result.grokking_epoch,
        history=train_result.history,
    )
    return cond.name, run_result


def _build_callbacks(cond: Condition) -> list:
    """Build default metric callbacks for a condition.

    Always attaches :class:`WeightNormCallback` and
    :class:`AttentionGradientNormCallback`.  If the condition has an
    ``oracle``, also attaches :class:`AttentionKLCallback`.
    """
    callbacks: list = [WeightNormCallback(), AttentionGradientNormCallback()]

    if cond.oracle is not None:
        callbacks.append(AttentionKLCallback(cond.oracle))

        if isinstance(cond.oracle, list):
            for layer_oracle in cond.oracle:
                if layer_oracle is not None:
                    positions = _oracle_to_positions(layer_oracle)
                    if positions:
                        callbacks.append(AttentionMassCallback(positions))
                        break  # one mass callback is enough
        else:
            positions = _oracle_to_positions(cond.oracle)
            if positions:
                callbacks.append(AttentionMassCallback(positions))

    callbacks.extend(cond.callbacks)

    return callbacks


def _oracle_to_positions(oracle: object) -> dict[int, list[int]]:
    """Extract {query_idx: [key_positions]} from an oracle tensor."""

    if not isinstance(oracle, torch.Tensor):
        return {}
    positions: dict[int, list[int]] = {}
    for q in range(oracle.shape[0]):
        row_sum = oracle[q].sum().item()
        if row_sum > 1e-10:
            active = (oracle[q] > 1e-10).nonzero(as_tuple=True)[0].tolist()
            positions[q] = active
    return positions
