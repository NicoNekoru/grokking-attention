"""Cross-task prior transfer on addition, parity, and permutation tasks.

Phase 1 trains a baseline on each task and extracts its empirical attention
prior. Phase 2 reruns baseline and KL-accelerated conditions using that prior.
"""

from __future__ import annotations

import torch

from src.config import ModelConfig, TrainConfig
from src.datasets import build_task
from src.experiments.config import Condition, ExperimentResult
from src.experiments.metrics import ExplainingAwayBoundCallback
from src.experiments.oracles import extract_attention_prior
from src.experiments.runner import run_experiment
from src.model import Transformer
from src.train import train
from src.utils import make_dataloader, resolve_device, set_seed


def _extract_empirical_prior(
    task_name: str,
    task_kwargs: dict,
    *,
    epochs: int,
    seed: int,
    model_config: ModelConfig,
    device: torch.device,
) -> torch.Tensor:
    """Train a baseline model to convergence and extract its attention prior."""
    ds_kwargs = {k: v for k, v in task_kwargs.items() if k not in ("batch_size", "test_batch_size")}
    train_ds = build_task(task_name, split="train", seed=seed, **ds_kwargs)
    test_ds = build_task(task_name, split="test", seed=seed, **ds_kwargs)
    meta = train_ds.metadata()
    batch_size = task_kwargs.get("batch_size") or len(train_ds)
    test_batch_size = task_kwargs.get("test_batch_size") or len(test_ds)
    cfg = TrainConfig(epochs=epochs, weight_decay=1.0, seed=seed)

    train_loader = make_dataloader(
        train_ds, batch_size=batch_size, shuffle=True,
        drop_last=True, device=device,
        configured_workers=cfg.dataloader_workers,
    )
    test_loader = make_dataloader(
        test_ds, batch_size=test_batch_size, shuffle=False,
        drop_last=False, device=device,
        configured_workers=cfg.dataloader_workers,
    )

    set_seed(seed)
    model = Transformer(
        vocab_size=meta.vocab_size, max_seq_len=meta.seq_len, cfg=model_config,
    )
    result = train(model, train_loader, test_loader, cfg)

    prior = extract_attention_prior(result.model, train_loader, device, layer_idx=-1).cpu()
    test_acc = result.history["test_acc"][-1] if result.history["test_acc"] else 0.0
    print(f"  [{task_name}] Baseline converged: test_acc={test_acc:.3f}")
    return prior


def run(
    seeds: tuple[int, ...] = (0,),
    epochs: int = 2000,
    discovery_epochs: int | None = None,
    save_dir: str | None = None,
) -> ExperimentResult:
    """Run the task diversity experiment.

    Args:
        seeds: Seeds for the evaluation phase (phase 2).
        epochs: Epochs for the evaluation runs.
        discovery_epochs: Epochs for the baseline discovery phase (phase 1).
            Defaults to ``epochs`` if not specified.
        save_dir: Checkpoint directory.
    """
    if discovery_epochs is None:
        discovery_epochs = epochs
    if not seeds:
        raise ValueError("task_diversity requires at least one seed")
    discovery_seed = seeds[0]

    model_config = ModelConfig(d_model=64, n_heads=4)
    device = resolve_device("auto")

    tasks = [
        ("add", "modular_addition", {"p": 113, "train_frac": 0.3}),
        ("parity", "k_sparse_parity", {"n": 10, "k": 3, "train_frac": 0.3,
                                        "secret_positions": (1, 4, 7)}),
        ("perm", "permutation_composition", {"n": 5, "train_frac": 0.3}),
    ]

    # Fix parity secret positions via the discovery seed if not specified.
    for i, (label, task_name, task_kwargs) in enumerate(tasks):
        if task_name == "k_sparse_parity" and "secret_positions" not in task_kwargs:
            from src.datasets.k_sparse_parity import KSparseParityDataset
            temp = KSparseParityDataset(
                n=task_kwargs["n"], k=task_kwargs["k"], seed=discovery_seed,
            )
            tasks[i] = (label, task_name, {**task_kwargs, "secret_positions": tuple(temp.secret_positions)})

    print("Task diversity: extracting empirical priors...")
    priors: dict[str, torch.Tensor] = {}
    for label, task_name, task_kwargs in tasks:
        print(f"  Training baseline for {label}...")
        priors[label] = _extract_empirical_prior(
            task_name, task_kwargs,
            epochs=discovery_epochs,
            seed=discovery_seed,
            model_config=model_config,
            device=device,
        )

    print("Task diversity: running evaluation conditions...")
    bound_cfg = {"weight_decay": 1.0, "retain_attn_logits_grad": True}
    conditions = []

    for label, task_name, task_kwargs in tasks:
        oracle = priors[label]
        conditions.append(Condition(
            f"{label}_baseline", task_name, task_kwargs,
            TrainConfig(epochs=epochs, **bound_cfg),
            oracle=oracle,
            callbacks=[ExplainingAwayBoundCallback()],
        ))
        conditions.append(Condition(
            f"{label}_kl", task_name, task_kwargs,
            TrainConfig(epochs=epochs, lambda_prior=1.0, **bound_cfg),
            prior=oracle, oracle=oracle,
            callbacks=[ExplainingAwayBoundCallback()],
        ))

    return run_experiment(
        "task_diversity",
        conditions,
        seeds=seeds,
        model_config=model_config,
        verbose=True,
        save_dir=save_dir,
    )


if __name__ == "__main__":
    run()
