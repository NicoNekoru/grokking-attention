"""CLI entry point for single-run training."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.datasets import build_task
from src.model import Transformer
from src.train import train


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="grokking-attention: train a single task")

    # Data
    parser.add_argument("--task", type=str, default="modular_addition")
    parser.add_argument("--p", type=int, default=113)
    parser.add_argument("--num-operands", type=int, default=2)
    parser.add_argument("--train-frac", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=None)

    # Model
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=int, default=4)

    # Training
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lambda-prior", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")

    # Prior
    parser.add_argument(
        "--prior-path", type=str, default=None,
        help="Path to a saved [T, T] prior tensor (.pt). If omitted, no prior is used.",
    )

    return parser.parse_args()


def main() -> None:
    """Build configs from CLI args, construct objects, and launch training."""
    args = _parse_args()

    data_cfg = DataConfig(
        task=args.task,
        p=args.p,
        num_operands=args.num_operands,
        train_frac=args.train_frac,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model_cfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        mlp_ratio=args.mlp_ratio,
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_grad_norm=args.max_grad_norm,
        lambda_prior=args.lambda_prior,
        seed=args.seed,
        device=args.device,
    )

    task_kwargs = dict(p=data_cfg.p, num_operands=data_cfg.num_operands, seed=data_cfg.seed)

    train_ds = build_task(data_cfg.task, split="train", train_frac=data_cfg.train_frac, **task_kwargs)
    test_ds = build_task(data_cfg.task, split="test", train_frac=data_cfg.train_frac, **task_kwargs)
    meta = train_ds.metadata()

    batch_size = data_cfg.batch_size if data_cfg.batch_size is not None else len(train_ds)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    prior = None
    if args.prior_path is not None:
        prior = torch.load(args.prior_path, weights_only=True)
        assert prior.shape == (meta.seq_len, meta.seq_len), (
            f"Prior shape {prior.shape} doesn't match seq_len {meta.seq_len}"
        )
        print(f"Prior: loaded from {args.prior_path} | shape={prior.shape}")
    else:
        print(f"Prior: None (baseline) | lambda={train_cfg.lambda_prior}")

    model = Transformer(vocab_size=meta.vocab_size, max_seq_len=meta.seq_len, cfg=model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters | seq_len={meta.seq_len} | vocab={meta.vocab_size}")
    print(f"Data:  {len(train_ds)} train, {len(test_ds)} test | batch_size={batch_size}")

    result = train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        cfg=train_cfg,
        prior=prior,
    )

    print(f"\nMemorization epoch: {result.memorization_epoch}")
    print(f"Grokking epoch:    {result.grokking_epoch}")


if __name__ == "__main__":
    main()
