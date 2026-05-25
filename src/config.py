"""Immutable configuration dataclasses for model, training, and data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Transformer architecture hyperparameters."""

    d_model: int = 128
    n_heads: int = 4
    mlp_ratio: int = 4

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            msg = f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            raise ValueError(msg)


@dataclass(frozen=True)
class TrainConfig:
    """Training loop hyperparameters."""

    epochs: int = 2000
    lr: float = 1e-3
    weight_decay: float = 1.0
    warmup_epochs: int = 10
    max_grad_norm: float = 1.0
    lambda_prior: float = 0.0  # KL divergence weight; 0.0 = baseline (no prior)
    qk_penalty: float = 0.0  # targeted W_Q/W_K L2 penalty strength; 0.0 = off
    seed: int = 42
    device: str = "auto"  # "auto" resolves to cuda > mps > cpu
    amp: bool | None = None  # None -> enable automatically on CUDA
    compile_model: bool | None = None  # None -> enable automatically on CUDA
    dataloader_workers: int | None = None  # None -> infer from device/dataset size
    log_every: int = 1  # evaluate, callback, and persist metrics every N epochs
    entropy_penalty: float = 0.0  # entropy minimization on attention weights
    l1_penalty: float = 0.0  # L1 sparsity on attention weights
    freeze_attention: bool = False  # freeze attention weights to oracle/init
    retain_attn_logits_grad: bool = False  # retain gradients for pre-softmax logits
    target_norm: float | None = None  # if set, project W_Q/W_K to this fixed Frobenius norm
    adam_betas: tuple[float, float] = (0.9, 0.999)  # optimizer momentum parameters


@dataclass(frozen=True)
class DataConfig:
    """Dataset construction parameters."""

    task: str = "modular_addition"  # registry key
    p: int = 113  # modulus (or group order, depending on task)
    num_operands: int = 2
    train_frac: float = 0.3
    batch_size: int | None = None  # None -> full training set as single batch
    seed: int = 42
