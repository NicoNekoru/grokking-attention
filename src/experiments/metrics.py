"""Metric callbacks for experiment instrumentation.

Each callback is invoked once per epoch after the eval phase and returns
a ``dict[str, float]`` of named metrics that get merged into the training
history.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

from src.train import MetricCallback, compute_kl_loss

__all__ = [
    "AttentionGradientNormCallback",
    "AttentionKLCallback",
    "AttentionMassCallback",
    "EmbeddingGeometryCallback",
    "ExplainingAwayBoundCallback",
    "WeightNormCallback",
]


class AttentionGradientNormCallback:
    """Per-layer Frobenius norms of the gradients for Q, K, and V weights.

    Produces keys like ``l1_wq_grad_norm``, ``l2_wk_grad_norm``, etc.
    Useful for Phase Diagram Verification.
    """

    requires_attn_weights = False

    def __call__(
        self,
        *,
        model: nn.Module,
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        blocks = [model.block1, model.block2]  # type: ignore[attr-defined]
        for i, block in enumerate(blocks, start=1):
            c_attn = block.attn.c_attn
            if c_attn.weight.grad is None:
                continue

            grad = c_attn.weight.grad
            d = block.attn.d_model
            metrics[f"l{i}_wq_grad_norm"] = torch.linalg.norm(grad[:d, :]).item()
            metrics[f"l{i}_wk_grad_norm"] = torch.linalg.norm(grad[d : 2 * d, :]).item()
            metrics[f"l{i}_wv_grad_norm"] = torch.linalg.norm(grad[2 * d :, :]).item()
        return metrics


class WeightNormCallback:
    """Per-layer Frobenius norms for Q, K, V, and MLP weights.

    Produces keys like ``l1_wq_norm``, ``l2_wk_norm``, ``l1_mlp_norm``, etc.
    """

    requires_attn_weights = False

    def __call__(
        self,
        *,
        model: nn.Module,
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        blocks = [model.block1, model.block2]  # type: ignore[attr-defined]
        for i, block in enumerate(blocks, start=1):
            c_attn_w = block.attn.c_attn.weight  # [3D, D]
            d = block.attn.d_model
            metrics[f"l{i}_wq_norm"] = torch.linalg.norm(c_attn_w[:d, :]).item()
            metrics[f"l{i}_wk_norm"] = torch.linalg.norm(c_attn_w[d : 2 * d, :]).item()
            metrics[f"l{i}_wv_norm"] = torch.linalg.norm(c_attn_w[2 * d :, :]).item()
            metrics[f"l{i}_mlp_norm"] = torch.linalg.norm(block.mlp[0].weight).item()

        metrics["mlp_norm"] = sum(v for k, v in metrics.items() if "mlp_norm" in k)
        return metrics


class AttentionKLCallback:
    """Per-layer KL(oracle || model_attention).

    Produces keys like ``l1_kl_oracle``, ``l2_kl_oracle``.

    Args:
        oracle: Per-layer oracle priors.  A bare ``Tensor`` is treated as
            layer-2-only.  ``None`` entries are skipped.
    """

    def __init__(self, oracle: Tensor | list[Tensor | None]) -> None:
        self.requires_attn_weights = True
        if isinstance(oracle, Tensor):
            self._oracles: list[Tensor | None] = [None, oracle]
        else:
            self._oracles = oracle

    def __call__(
        self,
        *,
        attn_weights: list[Tensor],
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for i, (layer_oracle, layer_attn) in enumerate(
            zip(self._oracles, attn_weights, strict=True), start=1,
        ):
            if layer_oracle is not None:
                device = layer_attn.device
                # Cache the oracle on-device after first call to avoid
                # repeated CPU->GPU copies on every eval epoch.
                if layer_oracle.device != device:
                    layer_oracle = layer_oracle.to(device)
                    self._oracles[i - 1] = layer_oracle
                metrics[f"l{i}_kl_oracle"] = compute_kl_loss(layer_attn, layer_oracle).item()
        return metrics


class AttentionMassCallback:
    """Mean attention mass on specified key positions for given query positions.

    Produces keys like ``l1_attn_mass_q4``, ``l2_attn_mass_q4``.

    Args:
        positions: Mapping from query index to list of key indices whose
            attention mass should be summed.  For example,
            ``{4: [1, 3]}`` measures how much the ``=`` token (position 4)
            attends to operand positions 1 and 3.
    """

    def __init__(self, positions: dict[int, Sequence[int]]) -> None:
        self.requires_attn_weights = True
        self._positions = positions

    def __call__(
        self,
        *,
        attn_weights: list[Tensor],
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for i, layer_attn in enumerate(attn_weights, start=1):
            for q_idx, k_positions in self._positions.items():
                mass = layer_attn[:, :, q_idx, k_positions].sum(dim=-1).mean()
                metrics[f"l{i}_attn_mass_q{q_idx}"] = mass.item()
        return metrics


class ExplainingAwayBoundCallback:
    """Track empirical attention gradient norm vs theoretical upper bound.

    Theorem: |dL/dell_j| <= 2 * L_f * ||W_V|| * sqrt(2 * L_CE)
    where L_f is the Lipschitz constant of the MLP + unembedding projection.
    """

    requires_attn_weights = False

    def __call__(
        self,
        *,
        model: nn.Module,
        train_loss: float,
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}

        w_u = model.lm_head.weight.detach().cpu()
        norm_u = torch.linalg.norm(w_u, ord=2).item()

        blocks = [model.block1, model.block2] # type: ignore[attr-defined]
        for i, block in enumerate(blocks, start=1):
            w_v_all = block.attn.c_attn.weight[2 * block.attn.d_model :, :].detach().cpu()
            norm_v = torch.linalg.norm(w_v_all, ord=2).item()

            # MLP Lipschitz constant (crude upper bound via Frobenius/Spectral)
            # L_f = ||W1|| * ||W2|| * ||W_U||
            w_mlp1 = block.mlp[0].weight.detach().cpu()
            w_mlp2 = block.mlp[2].weight.detach().cpu()
            l_f = (
                torch.linalg.norm(w_mlp1, ord=2).item() *
                torch.linalg.norm(w_mlp2, ord=2).item() *
                norm_u
            )

            bound = 2 * l_f * norm_v * (2 * train_loss) ** 0.5
            metrics[f"l{i}_grad_bound"] = bound

            att = block.attn.last_att_logits
            if att is not None and att.grad is not None:
                empirical = torch.linalg.norm(att.grad).item()
                metrics[f"l{i}_empirical_grad_norm"] = empirical
                if bound > 0:
                    metrics[f"l{i}_grad_bound_ratio"] = empirical / bound

        return metrics


class EmbeddingGeometryCallback:
    """Track geometric properties of the embedding space (Delta_emb).

    Specifically tracks:
      - Principal angles (max cosine similarity) between informative and
        distractor subspaces.
      - Minimal pairwise distance between informative embeddings.
    """

    requires_attn_weights = False

    def __init__(self, informative_indices: Sequence[int], distractor_indices: Sequence[int]) -> None:
        self.informative_indices = torch.tensor(informative_indices)
        self.distractor_indices = torch.tensor(distractor_indices)

    def __call__(
        self,
        *,
        model: nn.Module,
        **_: Any,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        emb = model.token_emb.weight.detach() # [V, D]

        s_star = emb[self.informative_indices] # [P, D]
        s_perp = emb[self.distractor_indices] # [D_p, D]

        # 1. Minimal pairwise distance in S*
        if len(s_star) > 1:
            # Manual computation to avoid torch.cdist MPS bugs
            dists = torch.norm(s_star[:, None, :] - s_star[None, :, :], dim=-1) # [P, P]
            # Fill diagonal with large number to find min non-self distance
            # (using 1e9 instead of inf to avoid MPS bugs)
            dists.fill_diagonal_(1e9)
            metrics["min_informative_dist"] = dists.min().item()

        # 2. Subspace incoherence delta (max cosine similarity)
        # We compute the principal angle by looking at the singular values of
        # the product of orthonormal bases.
        if len(s_star) > 0 and len(s_perp) > 0:
            # Orthonormalize both subspaces (ensure on CPU for MPS compatibility)
            s_star_cpu = s_star.T.cpu()
            s_perp_cpu = s_perp.T.cpu()
            q_star, _ = torch.linalg.qr(s_star_cpu) # [D, r1]
            q_perp, _ = torch.linalg.qr(s_perp_cpu) # [D, r2]

            # Principal cosines are singular values of Q_star.T @ Q_perp
            cosines = torch.linalg.svdvals(q_star.T @ q_perp)
            if len(cosines) > 0:
                metrics["subspace_incoherence"] = cosines[0].item() # max cosine

        return metrics


_wn: MetricCallback = WeightNormCallback()
_ak: MetricCallback = AttentionKLCallback(torch.zeros(2, 2))
_am: MetricCallback = AttentionMassCallback({0: [1]})
del _wn, _ak, _am
