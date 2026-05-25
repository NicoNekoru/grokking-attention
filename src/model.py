"""Two-layer causal transformer for grokking experiments.

Architecture:
  Layer 1 -- Diagonal attention (token-wise processing, no cross-token mixing)
  Layer 2 -- Full causal attention (graph aggregation / structural routing)

The model is a pure function: (token_ids) -> (logits, per_layer_attention_weights).
No prior injection logic lives here; the KL loss is computed externally against
the returned attention weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.config import ModelConfig

@dataclass
class ModelOutput:
    """Structured output from a forward pass."""

    logits: Tensor  # [B, T, V]
    attn_weights: list[Tensor]  # empty when attention weights were not requested


class SelfAttention(nn.Module):
    """Multi-head self-attention with configurable masking."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.last_att_logits: Tensor | None = None

    def forward(
        self,
        x: Tensor,
        *,
        causal: bool = True,
        return_attn_weights: bool = True,
        retain_attn_logits_grad: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute self-attention.

        Args:
            x: Input tensor of shape ``[B, T, D]``.
            causal: If ``True``, apply a lower-triangular causal mask.
                    If ``False``, apply a diagonal mask (token-wise only).

        Returns:
            A tuple ``(output, attn_weights)`` where output has shape
            ``[B, T, D]``. ``attn_weights`` is ``None`` when
            ``return_attn_weights`` is ``False``.
        """
        b, t, _d = x.size()

        qkv = self.c_attn(x)
        qkv = qkv.view(b, t, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if not return_attn_weights:
            if causal:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                mask = torch.full((t, t), float("-inf"), dtype=q.dtype, device=x.device)
                mask.fill_diagonal_(0.0)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            attn_weights = None
        else:
            scale = 1.0 / math.sqrt(self.d_head)
            att = (q @ k.transpose(-2, -1)) * scale

            # Mask construction
            if causal:
                mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
            else:
                mask = torch.eye(t, dtype=torch.bool, device=x.device)
            att = att.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

            if retain_attn_logits_grad and att.requires_grad:
                att.retain_grad()
                self.last_att_logits = att
            elif not retain_attn_logits_grad:
                # Needed by the optional L1-logit regularizer; avoid clobbering
                # retained training logits during no-grad eval passes.
                self.last_att_logits = att

            attn_weights = torch.nn.functional.softmax(att, dim=-1)
            y = attn_weights @ v

        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)
        y = self.c_proj(y)
        return y, attn_weights


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: LN -> Attn -> residual -> LN -> MLP -> residual."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, *, causal: bool) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )
        self.causal = causal

    def forward(
        self,
        x: Tensor,
        *,
        return_attn_weights: bool = True,
        retain_attn_logits_grad: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Forward pass. Returns ``(hidden_states, attn_weights)``."""
        attn_out, attn_weights = self.attn(
            self.ln_1(x),
            causal=self.causal,
            return_attn_weights=return_attn_weights,
            retain_attn_logits_grad=retain_attn_logits_grad,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, attn_weights


class Transformer(nn.Module):
    """Two-layer transformer for algorithmic reasoning / grokking tasks.

    Layer 1 uses diagonal (token-wise) attention.
    Layer 2 uses full causal attention.
    """

    def __init__(self, vocab_size: int, max_seq_len: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(max_seq_len, cfg.d_model)

        self.block1 = TransformerBlock(
            cfg.d_model, cfg.n_heads, cfg.mlp_ratio, causal=False,
        )
        self.block2 = TransformerBlock(
            cfg.d_model, cfg.n_heads, cfg.mlp_ratio, causal=True,
        )

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.retain_attn_logits_grad = False

        self.max_seq_len = max_seq_len
        self.register_buffer(
            "position_ids",
            torch.arange(max_seq_len, dtype=torch.long),
            persistent=False,
        )

    def forward(self, idx: Tensor, *, return_attn_weights: bool = True) -> ModelOutput:
        """Forward pass.

        Args:
            idx: Token indices of shape ``[B, T]``.

        Returns:
            :class:`ModelOutput` containing logits and per-layer attention weights.
        """
        _b, t = idx.size()
        if t > self.max_seq_len:
            msg = f"Sequence length {t} exceeds max_seq_len {self.max_seq_len}"
            raise ValueError(msg)

        pos = self.position_ids[:t]
        x = self.token_emb(idx) + self.pos_emb(pos).unsqueeze(0)

        x, attn_l1 = self.block1(x, return_attn_weights=return_attn_weights, retain_attn_logits_grad=self.retain_attn_logits_grad)
        x, attn_l2 = self.block2(x, return_attn_weights=return_attn_weights, retain_attn_logits_grad=self.retain_attn_logits_grad)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        attn_weights = []
        if attn_l1 is not None:
            attn_weights.append(attn_l1)
        if attn_l2 is not None:
            attn_weights.append(attn_l2)

        return ModelOutput(logits=logits, attn_weights=attn_weights)
