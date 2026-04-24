"""A DENSE decoder-only transformer for fair comparison with MoE.

Built using the same MOSAIC components (CausalSelfAttention, RMSNorm, Expert)
so the ONLY architectural difference from MoEModel is: one big FFN per block,
no router, no load-balance / z-loss.

Parameter-parity strategy:
    A single MoEModel block has `n_experts` experts of size d_ff each. We size
    the dense FFN to roughly match total active + expert params, defaulting to
    `d_ff_dense = n_experts * d_ff_moe / 2`, which is a reasonable middle
    ground (true parity depends on what you count). Callers can override.

Interface matches MoEModel:
    logits, loss_dict = model(idx, targets=targets)
    loss_dict keys: ce_loss, load_balance (==0), z_loss (==0), total_loss
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mosaic.attention import CausalSelfAttention
from mosaic.config import MoEConfig
from mosaic.expert import Expert, default_d_ff
from mosaic.model import RMSNorm


class DenseBlock(nn.Module):
    """Attention + dense SwiGLU FFN, both pre-normed, both residual."""

    def __init__(self, config: MoEConfig, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = Expert(config.d_model, d_ff, dropout=config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DenseModel(nn.Module):
    """Decoder-only transformer with a dense FFN per block.

    Args:
        config: MoEConfig. The MoE-specific fields (n_experts, top_k,
            load_balance_coef, z_loss_coef, capacity_factor) are ignored.
        d_ff: inner FFN dimension. Defaults to a rough param-parity choice
            (see module docstring).
    """

    def __init__(self, config: MoEConfig, d_ff: Optional[int] = None) -> None:
        super().__init__()
        self.config = config
        if d_ff is None:
            moe_d_ff = default_d_ff(config.d_model)
            # Parity heuristic: active params in MoE per token per block are
            # ~ top_k * d_model * d_ff. Match by scaling.
            d_ff = max(default_d_ff(config.d_model), moe_d_ff * max(config.top_k, 1))
        self.d_ff = d_ff

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DenseBlock(config, d_ff) for _ in range(config.n_layer)]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)

    def num_parameters(self, trainable_only: bool = True) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def forward(
        self, idx: Tensor, targets: Optional[Tensor] = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if idx.dim() != 2:
            raise ValueError(f"expected 2D idx, got {tuple(idx.shape)}")
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"seq len {T} > block_size {self.config.block_size}")

        x = self.embed_drop(self.token_embed(idx))
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        zero = logits.new_zeros(())
        if targets is None:
            return logits, {
                "load_balance": zero,
                "z_loss": zero,
                "total_loss": zero,
            }
        if targets.shape != idx.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
            )
        V = logits.size(-1)
        ce = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
        return logits, {
            "ce_loss": ce,
            "load_balance": zero,
            "z_loss": zero,
            "total_loss": ce,
        }
