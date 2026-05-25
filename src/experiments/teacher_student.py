"""Teacher-student structural distillation.

Train a teacher model, extract its empirical attention prior, and compare
oracle, teacher-distilled, and baseline student runs.
"""

from __future__ import annotations

import torch

from src.config import ModelConfig, TrainConfig
from src.datasets import build_task
from src.experiments.config import Condition, ExperimentResult
from src.experiments.oracles import make_sparse_oracle
from src.experiments.runner import run_experiment
from src.model import Transformer
from src.train import train
from src.utils import make_dataloader, resolve_device, set_seed


def run(
    task: str = "modular_addition",
    task_kwargs: dict | None = None,
    oracle: torch.Tensor | None = None,
    seeds: tuple[int, ...] = (0,),
    epochs: int = 2000,
    save_dir: str | None = None,
    *,
    teacher_epochs: int = 500,
) -> ExperimentResult:
    if task_kwargs is None:
        task_kwargs = {"p": 113, "train_frac": 0.3}
    if oracle is None:
        oracle = make_sparse_oracle(5, 4, [1, 3])
    if not seeds:
        raise ValueError("teacher_student requires at least one seed")
    teacher_seed = seeds[0]

    teacher_cfg = TrainConfig(epochs=teacher_epochs, weight_decay=1.0, seed=teacher_seed)
    device = resolve_device(teacher_cfg.device)

    train_ds = build_task(task, split="train", seed=teacher_seed, **task_kwargs)
    test_ds = build_task(task, split="test", seed=teacher_seed, **task_kwargs)
    meta = train_ds.metadata()
    batch_size = task_kwargs.get("batch_size") or len(train_ds)
    test_batch_size = task_kwargs.get("test_batch_size") or len(test_ds)

    train_loader = make_dataloader(
        train_ds, batch_size=batch_size, shuffle=True,
        drop_last=True, device=device,
    )
    test_loader = make_dataloader(
        test_ds, batch_size=test_batch_size, shuffle=False,
        drop_last=False, device=device,
    )

    teacher_model_cfg = ModelConfig(d_model=32, n_heads=2)
    set_seed(teacher_seed)
    teacher_model = Transformer(
        vocab_size=meta.vocab_size, max_seq_len=meta.seq_len, cfg=teacher_model_cfg,
    )

    print("Training Teacher model...")
    teacher_res = train(teacher_model, train_loader, test_loader, teacher_cfg)

    x, _ = next(iter(train_loader))
    teacher_res.model.eval()
    with torch.no_grad():
        out = teacher_res.model(x.to(device), return_attn_weights=True)
        proxy_prior = out.attn_weights[-1].mean(dim=(0, 1)).cpu()
        proxy_prior.fill_diagonal_(0)
        proxy_prior /= proxy_prior.sum(dim=-1, keepdim=True) + 1e-10

    conditions = [
        Condition(
            name="baseline",
            task_name=task,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, weight_decay=1.0),
            oracle=oracle,
        ),
        Condition(
            name="oracle_prior",
            task_name=task,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, weight_decay=1.0, lambda_prior=1.0),
            prior=oracle,
            oracle=oracle,
        ),
        Condition(
            name="teacher_distillation",
            task_name=task,
            task_kwargs=task_kwargs,
            train_config=TrainConfig(epochs=epochs, weight_decay=1.0, lambda_prior=1.0),
            prior=proxy_prior,
            oracle=oracle,
        ),
    ]

    return run_experiment(
        "teacher_student",
        conditions,
        seeds=seeds,
        model_config=ModelConfig(d_model=64, n_heads=4),
        verbose=True, save_dir=save_dir)


if __name__ == "__main__":
    run()
