"""Training loop with optional KL-divergence Bayesian prior regularization.

The only injection mechanism is KL(prior || model_attention), weighted by
``lambda_prior``.  The prior is an opaque attention distribution supplied
externally --- it could be a hand-crafted oracle, an empirically extracted
attention matrix from a previous run, or ``None`` for baseline.

Supports per-layer priors (``list[Tensor | None]``), callable prior schedules
(for annealing), and metric callbacks for experiment instrumentation.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import TrainConfig
from src.model import ModelOutput, Transformer
from src.utils import configure_torch_runtime, in_notebook_runtime, resolve_device, set_seed

PriorArg = Tensor | list[Tensor | None] | Callable[[int, Tensor | None], list[Tensor | None]] | None
"""Accepted prior types for :func:`train`.

- ``None`` -- no prior (baseline).
- ``Tensor`` of shape ``[T, T]`` -- applied to the last layer only.
- ``list[Tensor | None]`` -- one per layer; ``None`` entries are skipped.
- ``Callable[[int, Tensor | None], list[Tensor | None]]`` -- called with (epoch, x),
  returns per-layer priors. x is the current batch input (for dynamic priors).
"""


class MetricCallback(Protocol):
    """Protocol for per-epoch metric computation.

    Callbacks are invoked at the end of each epoch's eval phase.  They
    receive the model (for weight inspection) and the attention weights
    from the last eval batch (for attention analysis).
    """

    def __call__(
        self,
        *,
        model: nn.Module,
        attn_weights: list[Tensor],
        epoch: int,
    ) -> dict[str, float]:
        """Return named scalar metrics for this epoch."""
        ...


@dataclass
class TrainResult:
    """Everything returned after a training run."""

    model: nn.Module
    memorization_epoch: int = -1  # first epoch with train_acc > 0.99
    grokking_epoch: int = -1  # first epoch with test_acc > 0.99
    history: dict[str, list[Any]] = field(default_factory=lambda: {
        "epoch": [],
        "optimizer_step": [],
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    })


def compute_kl_loss(
    attn_weights: Tensor,
    prior: Tensor,
) -> Tensor:
    """Compute KL(prior || model) over all query rows that have nonzero prior mass.

    Args:
        attn_weights: Shape ``[B, H, T, T]`` --- attention probabilities from
            the model.
        prior: Shape ``[T, T]`` or ``[B, T, T]`` --- target attention distribution.
            Each row ``prior[..., q, :]`` is the desired distribution for query
            position ``q``. Rows that sum to zero are skipped.

    Returns:
        Scalar KL divergence averaged over batch, heads, and active query rows.
    """
    eps = 1e-10
    attn_weights = attn_weights.float()
    prior = prior.float()

    if prior.ndim == 2:
        row_sums = prior.sum(dim=-1)
        active_rows = row_sums > eps
        if not active_rows.any():
            return torch.tensor(0.0, device=attn_weights.device)

        active_prior = prior[active_rows]  # [Q, T]
        active_attn = attn_weights[:, :, active_rows, :]  # [B, H, Q, T]
        log_q = torch.log(active_attn + eps)
        prior_view = active_prior.view(
            1, 1, active_prior.size(0), active_prior.size(1),
        )
        log_p = torch.log(active_prior + eps).view(
            1, 1, active_prior.size(0), active_prior.size(1),
        )
        kl = (prior_view * (log_p - log_q)).sum(dim=-1)
        return kl.mean()

    row_sums = prior.sum(dim=-1)  # [B, T]
    active_mask = row_sums > eps  # [B, T]

    if not active_mask.any():
        return torch.tensor(0.0, device=attn_weights.device)

    B, H, T, _ = attn_weights.shape
    flat_prior = prior.reshape(B * T, T)
    flat_attn = attn_weights.transpose(1, 2).reshape(B * T, H, T)
    flat_mask = active_mask.reshape(B * T)

    active_prior = flat_prior[flat_mask]  # [N, T]
    active_attn = flat_attn[flat_mask]    # [N, H, T]

    log_q = torch.log(active_attn + eps)
    log_p = torch.log(active_prior.unsqueeze(1) + eps)  # [N, 1, T]

    kl = (active_prior.unsqueeze(1) * (log_p - log_q)).sum(dim=-1)  # [N, H]
    return kl.mean()


N_LAYERS = 2


def _normalize_prior(prior: PriorArg) -> list[Tensor | None] | Callable[[int], list[Tensor | None]]:
    """Normalize a prior argument to a consistent internal representation.

    Returns either a static ``list[Tensor | None]`` (one per layer) or a
    callable schedule that returns such a list given an epoch index.
    """
    if prior is None:
        return [None] * N_LAYERS
    if callable(prior):
        return prior
    if isinstance(prior, Tensor):
        result: list[Tensor | None] = [None] * N_LAYERS
        result[-1] = prior
        return result
    return prior


def _resolve_epoch_prior(
    prior: list[Tensor | None] | Callable[[int, Tensor | None], list[Tensor | None]],
    epoch: int,
    x: Tensor | None = None,
    *,
    accepts_batch: bool | None = None,
) -> list[Tensor | None]:
    """Get the per-layer prior for a specific epoch and optionally batch input x."""
    if callable(prior):
        if accepts_batch is None:
            accepts_batch = _callable_prior_accepts_batch(prior)
        if accepts_batch:
            return prior(epoch, x)
        return prior(epoch) # type: ignore[call-arg]
    return prior


def _callable_prior_accepts_batch(prior: Callable) -> bool:  # type: ignore[type-arg]
    """Return whether a prior schedule expects ``(epoch, x)``."""
    import inspect

    return len(inspect.signature(prior).parameters) >= 2


def _callbacks_require_attn_weights(callbacks: Sequence[MetricCallback]) -> bool:
    """Return whether any callback needs per-layer attention tensors."""
    return any(getattr(cb, "requires_attn_weights", False) for cb in callbacks)


def _should_enable_amp(device: torch.device, enabled: bool | None) -> bool:
    """Enable AMP automatically on CUDA and MPS unless explicitly disabled."""
    if enabled is not None:
        return enabled and device.type in ("cuda", "mps")
    return device.type in ("cuda", "mps")


def _amp_dtype_for_device(device: torch.device) -> torch.dtype:
    """Choose the preferred reduced-precision dtype for autocast."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    # MPS supports float16 well, bfloat16 support is newer/variable
    return torch.float16


def _should_compile_model(device: torch.device, enabled: bool | None) -> bool:
    """Enable ``torch.compile`` automatically on CUDA when available."""
    if not hasattr(torch, "compile") or device.type != "cuda":
        return False
    if in_notebook_runtime():
        return False
    if enabled is not None:
        return enabled
    return True


def _mark_compile_step(compiled_model: bool) -> None:
    """Advance the CUDA graph step for compiled CUDA runs when supported."""
    if not compiled_model:
        return
    compiler = getattr(torch, "compiler", None)
    if compiler is None or not hasattr(compiler, "cudagraph_mark_step_begin"):
        return
    compiler.cudagraph_mark_step_begin()


class _OnDeviceBatches:
    """Iterable that yields shuffled mini-batches sliced from a single
    on-device tensor pair.

    Used for small datasets that fit on the GPU but are iterated as multiple
    mini-batches. Re-shuffles indices each iteration to match DataLoader
    semantics, but skips CPU→device copies entirely.
    """

    def __init__(
        self,
        x: Tensor,
        y: Tensor,
        *,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
    ) -> None:
        self.x = x
        self.y = y
        self.batch_size = max(1, batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.n = x.size(0)

    def __iter__(self):  # noqa: ANN204
        n = self.n
        if self.shuffle:
            idx = torch.randperm(n, device=self.x.device)
        else:
            idx = torch.arange(n, device=self.x.device)
        end = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for start in range(0, end, self.batch_size):
            sel = idx[start : start + self.batch_size]
            yield self.x[sel], self.y[sel]

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size
        return (self.n + self.batch_size - 1) // self.batch_size


def _preload_to_device(
    loader: DataLoader,  # type: ignore[type-arg]
    device: torch.device,
) -> _OnDeviceBatches | None:
    """Pre-load the entire dataset onto ``device`` to skip per-epoch transfers.

    Works for both full-batch and multi-batch loaders, as long as the dataset
    fits on the device (≤50k samples).  Returns an :class:`_OnDeviceBatches`
    that re-shuffles each iteration and yields slices without copying.
    """
    from torch.utils.data import DataLoader
    if not isinstance(loader, DataLoader):
        return None
    dataset = getattr(loader, "dataset", None)
    dataset_len = len(dataset) if dataset is not None else 0
    if dataset_len == 0 or dataset_len > 50_000:
        return None

    # Materialize the full dataset once, on device.
    xs: list[Tensor] = []
    ys: list[Tensor] = []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    if not xs:
        return None
    full_x = torch.cat(xs, dim=0).to(device)
    full_y = torch.cat(ys, dim=0).to(device)

    batch_size = loader.batch_size or full_x.size(0)
    return _OnDeviceBatches(
        full_x, full_y,
        batch_size=batch_size,
        shuffle=bool(getattr(loader, "_shuffle", False)) or _loader_shuffles(loader),
        drop_last=bool(getattr(loader, "drop_last", False)),
    )


def _loader_shuffles(loader: DataLoader) -> bool:  # type: ignore[type-arg]
    """Detect whether a DataLoader was constructed with shuffle=True.

    PyTorch hides this in the sampler type; checking for RandomSampler is the
    documented approach.
    """
    from torch.utils.data import RandomSampler
    return isinstance(getattr(loader, "sampler", None), RandomSampler)


def _preload_eval_to_device(
    test_loader: DataLoader | dict[str, DataLoader],  # type: ignore[type-arg]
    device: torch.device,
) -> dict[str, _OnDeviceBatches]:
    """Preload every evaluation loader that fits on the device."""
    loaders = {"test": test_loader} if isinstance(test_loader, DataLoader) else test_loader
    preloaded: dict[str, _OnDeviceBatches] = {}
    for name, loader in loaders.items():
        batches = _preload_to_device(loader, device)
        if batches is not None:
            preloaded[name] = batches
    return preloaded


def _compute_qk_penalty(model: nn.Module) -> Tensor:
    """Sum of squared Frobenius norms of all W_Q and W_K matrices."""
    penalty: Tensor | None = None
    for block in [model.block1, model.block2]:  # type: ignore[attr-defined]
        w = block.attn.c_attn.weight  # [3D, D]
        d = block.attn.d_model
        wq = w[:d, :]
        wk = w[d : 2 * d, :]
        term = wq.pow(2).sum() + wk.pow(2).sum()
        penalty = term if penalty is None else penalty + term
    assert penalty is not None
    return penalty


def _apply_norm_projection(model: nn.Module, target_norm: float) -> None:
    """Project W_Q and W_K matrices to a fixed Frobenius norm."""
    with torch.no_grad():
        for block in [model.block1, model.block2]:  # type: ignore[attr-defined]
            w = block.attn.c_attn.weight
            d = block.attn.d_model
            # W_Q, W_K, W_V are stacked in c_attn
            # We only project W_Q and W_K
            for i in range(2):
                start, end = i * d, (i + 1) * d
                weight = w[start:end, :]
                current_norm = torch.norm(weight, p="fro")
                if current_norm > 1e-6:
                    w[start:end, :] *= target_norm / current_norm


def train(
    model: Transformer,
    train_loader: DataLoader,  # type: ignore[type-arg]
    test_loader: DataLoader | dict[str, DataLoader],  # type: ignore[type-arg]
    cfg: TrainConfig,
    *,
    prior: PriorArg = None,
    callbacks: Sequence[MetricCallback] = (),
) -> TrainResult:
    """Run the full training loop.

    Args:
        model: The transformer to train.
        train_loader: Training data.
        test_loader: Evaluation data.
        cfg: Training hyperparameters.
        prior: Optional attention prior distribution.  Accepts:

            - ``None`` --- baseline, no KL regularization.
            - ``Tensor`` of shape ``[T, T]`` --- applied to the last layer.
            - ``list[Tensor | None]`` --- per-layer priors.
            - ``Callable[[int], list[Tensor | None]]`` --- epoch-dependent
              schedule (e.g., for annealing).

        callbacks: Sequence of :class:`MetricCallback` instances invoked
            after each eval phase.  Their returned metrics are merged into
            ``TrainResult.history``.

    Returns:
        A :class:`TrainResult` with the trained model, milestone epochs,
        and per-epoch metric history.
    """
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    configure_torch_runtime(device)
    model = model.to(device)
    compiled_model = False

    if _should_compile_model(device, cfg.compile_model):
        try:
            model = torch.compile(model, mode="max-autotune-no-cudagraphs")  # type: ignore[assignment]
            compiled_model = True
        except Exception as exc:
            print(f"Warning: torch.compile unavailable for this run ({exc})", file=sys.stderr)

    model.retain_attn_logits_grad = cfg.retain_attn_logits_grad

    if cfg.freeze_attention:
        for block in [model.block1, model.block2]:
            for param in block.attn.parameters():
                param.requires_grad = False

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.adam_betas
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    use_amp = _should_enable_amp(device, cfg.amp)
    amp_dtype = _amp_dtype_for_device(device) if use_amp else torch.float32
    scaler = torch.amp.GradScaler(
        device.type if device.type != "cpu" else "cuda",
        enabled=use_amp and amp_dtype == torch.float16,
    )
    autocast = partial(torch.autocast, device_type=device.type, dtype=amp_dtype, enabled=use_amp)
    log_every = max(1, cfg.log_every)

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=cfg.warmup_epochs,
    )

    normalized_prior = _normalize_prior(prior)
    prior_accepts_batch = (
        _callable_prior_accepts_batch(normalized_prior)
        if callable(normalized_prior)
        else False
    )
    if isinstance(normalized_prior, list):
        normalized_prior = [
            p.to(device) if p is not None else None for p in normalized_prior
        ]

    preloaded_train = _preload_to_device(train_loader, device)
    preloaded_eval = _preload_eval_to_device(test_loader, device)

    result = TrainResult(model=model)
    optimizer_step = 0

    for epoch in tqdm(range(cfg.epochs), desc="Training", file=sys.stderr):
        should_log = epoch % log_every == 0 or epoch == cfg.epochs - 1
        is_dynamic_prior = callable(normalized_prior) and prior_accepts_batch
        if is_dynamic_prior:
            epoch_prior = [None] * N_LAYERS
        else:
            epoch_prior = _resolve_epoch_prior(
                normalized_prior,
                epoch,
                accepts_batch=prior_accepts_batch,
            )
        if callable(normalized_prior) and not is_dynamic_prior:
            epoch_prior = [
                p.to(device) if p is not None else None for p in epoch_prior
            ]

        use_entropy = cfg.entropy_penalty > 0.0
        use_l1 = cfg.l1_penalty > 0.0
        need_static_prior_attn = (
            not is_dynamic_prior
            and cfg.lambda_prior > 0.0
            and any(p is not None for p in epoch_prior)
        )
        need_dynamic_prior_attn = is_dynamic_prior and cfg.lambda_prior > 0.0
        need_attn = (
            need_static_prior_attn
            or need_dynamic_prior_attn
            or use_entropy
            or use_l1
            or cfg.retain_attn_logits_grad
        )
        need_eval_attn = _callbacks_require_attn_weights(callbacks)

        model.train()
        # Accumulate on-device to avoid per-step CPU↔GPU syncs.  Calling
        # `.item()` every minibatch serializes H100's async dispatch and
        # dominates wall time for small models with many small batches.
        loss_acc = torch.zeros((), device=device) if should_log else None
        correct_acc = torch.zeros((), device=device, dtype=torch.long) if should_log else None
        total_acc = torch.zeros((), device=device, dtype=torch.long) if should_log else None

        for x, y in (preloaded_train or train_loader):
            if preloaded_train is None:
                x = x.to(device, non_blocking=device.type in ("cuda", "mps"))
                y = y.to(device, non_blocking=device.type in ("cuda", "mps"))
            b = x.size(0)

            optimizer.zero_grad(set_to_none=True)
            _mark_compile_step(compiled_model)
            with autocast():
                out: ModelOutput = model(x, return_attn_weights=need_attn)

                loss = criterion(out.logits.view(-1, out.logits.size(-1)), y.view(-1))

                if cfg.lambda_prior > 0.0:
                    current_prior = epoch_prior
                    if is_dynamic_prior:
                        current_prior = _resolve_epoch_prior(
                            normalized_prior,
                            epoch,
                            x,
                            accepts_batch=prior_accepts_batch,
                        )
                        current_prior = [p.to(device) if p is not None else None for p in current_prior]

                    if any(p is not None for p in current_prior):
                        total_kl = torch.tensor(0.0, device=device)
                        for layer_prior, layer_attn in zip(current_prior, out.attn_weights, strict=True):
                            if layer_prior is not None:
                                total_kl = total_kl + compute_kl_loss(layer_attn, layer_prior)
                        loss = loss + cfg.lambda_prior * total_kl

                if cfg.qk_penalty > 0.0:
                    loss = loss + cfg.qk_penalty * _compute_qk_penalty(model)

                if use_entropy:
                    eps = 1e-10
                    for layer_attn in out.attn_weights:
                        entropy = -(layer_attn * torch.log(layer_attn + eps)).sum(dim=-1).mean()
                        loss = loss + cfg.entropy_penalty * entropy

                # L1 sparsity on pre-softmax attention logits.
                # L1 on post-softmax weights is constant (rows sum to 1), so we
                # penalize the magnitude of the logits instead.  This encourages
                # small logits → dampened attention, serving as a generic
                # (non-targeted) sparsity baseline for the regularizer comparison.
                if use_l1:
                    for block in [model.block1, model.block2]:  # type: ignore[attr-defined]
                        logits = block.attn.last_att_logits
                        if logits is not None:
                            loss = loss + cfg.l1_penalty * logits.abs().mean()

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)
                optimizer.step()

            if cfg.target_norm is not None:
                _apply_norm_projection(model, cfg.target_norm)

            optimizer_step += 1
            if should_log:
                assert loss_acc is not None
                assert correct_acc is not None
                assert total_acc is not None
                loss_acc += loss.detach() * b
                with torch.no_grad():
                    supervised = y != -100  # [B, T]
                    preds = out.logits.argmax(dim=-1)  # [B, T]
                    correct_acc += ((preds == y) & supervised).sum()
                    total_acc += supervised.sum()

        if not should_log:
            warmup_scheduler.step()
            continue

        assert loss_acc is not None
        assert correct_acc is not None
        assert total_acc is not None

        # Sync only on logged epochs.
        epoch_total = int(total_acc.item())
        epoch_correct = int(correct_acc.item())
        epoch_loss = float(loss_acc.item())
        train_acc = epoch_correct / epoch_total if epoch_total else 0.0
        train_loss = epoch_loss / epoch_total if epoch_total else 0.0

        if result.memorization_epoch == -1 and train_acc > 0.99:
            result.memorization_epoch = epoch

        model.eval()

        loaders = {"test": test_loader} if isinstance(test_loader, DataLoader) else test_loader
        last_eval_attn: list[Tensor] = []

        for loader_name, loader in loaders.items():
            loss_acc_eval = torch.zeros((), device=device)
            correct_acc_eval = torch.zeros((), device=device, dtype=torch.long)
            total_acc_eval = torch.zeros((), device=device, dtype=torch.long)

            # Use preloaded full-batch evaluation data when available.
            eval_batches = preloaded_eval.get(loader_name)
            eval_source = eval_batches or loader

            with torch.no_grad():
                for x_t, y_t in eval_source:
                    if eval_batches is None:
                        x_t = x_t.to(device, non_blocking=device.type in ("cuda", "mps"))
                        y_t = y_t.to(device, non_blocking=device.type in ("cuda", "mps"))
                    b_t = x_t.size(0)

                    _mark_compile_step(compiled_model)
                    with autocast():
                        out_t: ModelOutput = model(x_t, return_attn_weights=need_eval_attn)
                        loss_t = criterion(
                            out_t.logits.view(-1, out_t.logits.size(-1)), y_t.view(-1),
                        )
                    loss_acc_eval += loss_t.detach() * b_t

                    supervised_t = y_t != -100
                    preds_t = out_t.logits.argmax(dim=-1)
                    correct_acc_eval += ((preds_t == y_t) & supervised_t).sum()
                    total_acc_eval += supervised_t.sum()

                    if loader_name == "test":
                        last_eval_attn = out_t.attn_weights  # keep last batch for callbacks

            total = int(total_acc_eval.item())
            acc = int(correct_acc_eval.item()) / total if total else 0.0
            loss = float(loss_acc_eval.item()) / total if total else 0.0

            # Record in history: test loader uses "test_acc"/"test_loss",
            # extra loaders use "{name}_acc"/"{name}_loss"
            if loader_name == "test":
                test_acc = acc
                test_loss = loss
                if result.grokking_epoch == -1 and test_acc > 0.99:
                    result.grokking_epoch = epoch
            else:
                result.history.setdefault(f"{loader_name}_acc", []).append(acc)
                result.history.setdefault(f"{loader_name}_loss", []).append(loss)

        for cb in callbacks:
            cb_metrics = cb(
                model=model,
                attn_weights=last_eval_attn,
                epoch=epoch,
                train_loss=train_loss,
                test_loss=test_loss,
                train_acc=train_acc,
                test_acc=test_acc,
            )
            for k, v in cb_metrics.items():
                result.history.setdefault(k, []).append(v)

        result.history["epoch"].append(epoch)
        result.history["optimizer_step"].append(optimizer_step)
        result.history["train_loss"].append(train_loss)
        result.history["train_acc"].append(train_acc)
        result.history["test_loss"].append(test_loss)
        result.history["test_acc"].append(test_acc)

        warmup_scheduler.step()

    return result
