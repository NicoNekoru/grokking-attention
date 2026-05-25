"""Comparison to Minegishi et al.: lottery ticket vs. attention prior.

Train baseline to grokking.  Extract:
  (a) Magnitude-pruned lottery ticket (their method).
  (b) Attention prior (our method).
Apply each independently to a fresh model.  Also combine both.
Compare grokking epoch.

The lottery ticket method: train to convergence, zero out weights below
a threshold, reset remaining weights to their init values, retrain.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from torch import Tensor

from src.config import ModelConfig, TrainConfig
from src.datasets import build_task
from src.experiments.config import ExperimentResult, RunResult
from src.experiments.oracles import extract_attention_prior
from src.model import Transformer
from src.train import train
from src.utils import make_dataloader, resolve_device, set_seed

def extract_lottery_ticket(
    model: Transformer,
    init_state: dict[str, Tensor],
    prune_fraction: float = 0.8,
) -> dict[str, Tensor]:
    """Extract a lottery ticket from a trained model.

    Computes a global magnitude-based mask (top ``1 - prune_fraction``
    weights survive), then resets surviving weights to their initial values.

    Args:
        model: The trained model.
        init_state: The model's state dict at initialization.
        prune_fraction: Fraction of weights to zero out (0.8 = keep top 20%).

    Returns:
        A new state dict with the lottery ticket weights.
    """
    all_weights = []
    for name, param in model.named_parameters():
        if "weight" in name:
            all_weights.append(param.data.abs().flatten())

    all_flat = torch.cat(all_weights)
    threshold = torch.quantile(all_flat, prune_fraction)

    ticket_state = {}
    trained_params = dict(model.named_parameters())
    for name, param in init_state.items():
        if "weight" in name and name in trained_params:
            # Compute mask on CPU to avoid unnecessary GPU round-trip
            mask = trained_params[name].data.cpu().abs() >= threshold.cpu()
            ticket_state[name] = param * mask.float()
        else:
            ticket_state[name] = param.clone()

    return ticket_state


def run(
    task_name: str,
    task_kwargs: dict,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    discovery_epochs: int = 5000,
    retrain_epochs: int = 5000,
    prune_fraction: float = 0.8,
    lambda_prior: float = 1.0,
    model_config: ModelConfig | None = None,
    device_str: str = "auto",
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run the lottery-ticket vs. attention-prior comparison.

    Phase 1: Train baseline to grokking (discovery run).
    Phase 2: Extract lottery ticket mask and attention prior.
    Phase 3: Retrain 4 conditions: baseline, lottery ticket, attention prior, combined.

    Returns:
        :class:`ExperimentResult` with 4 conditions.
    """
    if model_config is None:
        model_config = ModelConfig()
    device = resolve_device(device_str)

    # For lottery ticket conditions, we need custom model initialization.
    # Run discovery per seed so the ticket/prior are not shared across seeds.
    print("Running comparison experiment...")
    result = ExperimentResult(name=f"comparison_{task_name}", conditions=[])
    result.runs = {
        "baseline": [],
        "lottery_ticket": [],
        "attention_prior": [],
        "combined": [],
    }

    ds_kwargs = {
        k: v for k, v in task_kwargs.items()
        if k not in ("batch_size", "test_batch_size")
    }

    for seed in seeds:
        print(f"comparison seed={seed} | discovery")
        discovery_cfg = TrainConfig(epochs=discovery_epochs, seed=seed, device=device_str)
        train_ds = build_task(task_name, split="train", seed=seed, **ds_kwargs)
        test_ds = build_task(task_name, split="test", seed=seed, **ds_kwargs)
        meta = train_ds.metadata()

        batch_size = task_kwargs.get("batch_size") or len(train_ds)
        test_batch_size = task_kwargs.get("test_batch_size") or len(test_ds)
        train_loader = make_dataloader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            device=device,
            configured_workers=discovery_cfg.dataloader_workers,
        )
        test_loader = make_dataloader(
            test_ds,
            batch_size=test_batch_size,
            shuffle=False,
            drop_last=False,
            device=device,
            configured_workers=discovery_cfg.dataloader_workers,
        )

        set_seed(seed)
        model = Transformer(
            vocab_size=meta.vocab_size, max_seq_len=meta.seq_len, cfg=model_config,
        )
        init_state = copy.deepcopy(model.state_dict())
        discovery_result = train(model, train_loader, test_loader, discovery_cfg)

        ticket_state = extract_lottery_ticket(
            discovery_result.model, init_state, prune_fraction,  # type: ignore[arg-type]
        )
        attn_prior = extract_attention_prior(
            discovery_result.model, test_loader, device, layer_idx=-1,  # type: ignore[arg-type]
        ).cpu()

        condition_specs: list[tuple[str, dict[str, Tensor] | None, Tensor | None]] = [
            ("baseline", None, None),
            ("lottery_ticket", ticket_state, None),
            ("attention_prior", None, attn_prior),
            ("combined", ticket_state, attn_prior),
        ]

        for cond_name, maybe_state, maybe_prior in condition_specs:
            print(f"comparison seed={seed} | {cond_name}")
            cfg = TrainConfig(
                epochs=retrain_epochs, seed=seed, device=device_str,
                lambda_prior=lambda_prior if maybe_prior is not None else 0.0,
            )

            # Fresh model, optionally with lottery ticket init. Seed before
            # construction so same-seed conditions are initialized fairly.
            set_seed(seed)
            m = Transformer(vocab_size=meta.vocab_size, max_seq_len=meta.seq_len, cfg=model_config)
            if maybe_state is not None:
                m.load_state_dict(maybe_state)

            tr_ds = build_task(task_name, split="train", seed=seed, **ds_kwargs)
            te_ds = build_task(task_name, split="test", seed=seed, **ds_kwargs)
            tr_batch_size = task_kwargs.get("batch_size") or len(tr_ds)
            te_batch_size = task_kwargs.get("test_batch_size") or len(te_ds)
            tr_loader = make_dataloader(
                tr_ds,
                batch_size=tr_batch_size,
                shuffle=True,
                drop_last=True,
                device=device,
                configured_workers=cfg.dataloader_workers,
            )
            te_loader = make_dataloader(
                te_ds,
                batch_size=te_batch_size,
                shuffle=False,
                drop_last=False,
                device=device,
                configured_workers=cfg.dataloader_workers,
            )

            tr_result = train(m, tr_loader, te_loader, cfg, prior=maybe_prior)

            result.runs[cond_name].append(RunResult(
                seed=seed,
                memorization_epoch=tr_result.memorization_epoch,
                grokking_epoch=tr_result.grokking_epoch,
                history=tr_result.history,
            ))

    if save_dir is not None:
        import os
        ckpt_dir = os.path.join(save_dir, result.name)
        os.makedirs(ckpt_dir, exist_ok=True)
        result.save(os.path.join(ckpt_dir, "results.pt"))
        print(f"  Saved results.pt to {ckpt_dir}")

    return result
