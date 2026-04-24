"""MOSAIC decoder-only transformer with MoE feed-forward layers.

Architecture (per block):
    x = x + Attn(RMSNorm(x))
    moe_out, aux = MoE(RMSNorm(x))
    x = x + moe_out

Final: RMSNorm + tied LM head.

Returns (logits, loss_dict) where loss_dict contains ce_loss (if targets
given), load_balance, z_loss, and total_loss (weighted sum).
"""

from __future__ import annotations

from typing import Optional, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention import CausalSelfAttention
from .config import MoEConfig
from .moe_layer import MoELayer


class LossDict(TypedDict, total=False):
    """Outputs of MoEModel.forward's loss dict.

    Keys:
        ce_loss: Cross-entropy LM loss (present only when targets given).
        load_balance: Summed load-balance loss across all MoE layers (already
            multiplied by n_experts inside the router; the top-level
            coefficient alpha is applied in total_loss).
        z_loss: Summed router z-loss across all MoE layers.
        total_loss: ce_loss + alpha*load_balance + beta*z_loss when targets
            are given; otherwise alpha*load_balance + beta*z_loss.
    """

    ce_loss: Tensor
    load_balance: Tensor
    z_loss: Tensor
    total_loss: Tensor


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (LLaMA-style)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        # Compute in float32 for numerical stability, cast back.
        orig_dtype = x.dtype
        x_f = x.float()
        rms = x_f.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f * rms).to(orig_dtype) * self.weight


class MoEBlock(nn.Module):
    """Single decoder block: pre-norm attention + pre-norm MoE."""

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.moe = MoELayer(config)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (x, load_balance, z_loss)."""
        x = x + self.attn(self.norm1(x))
        moe_out, aux = self.moe(self.norm2(x))
        x = x + moe_out
        return x, aux["load_balance"], aux["z_loss"]


class MoEModel(nn.Module):
    """Decoder-only MoE transformer.

    Args:
        config: MoEConfig with sizes, expert counts, and loss coefficients.
    """

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [MoEBlock(config) for _ in range(config.n_layer)]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie weights between input embedding and LM head (standard GPT/LLaMA).
        self.lm_head.weight = self.token_embed.weight

        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ API

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Total parameter count. Tied LM head is counted only once."""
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
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, LossDict]:
        """Run the model.

        Args:
            idx: (B, T) long tensor of token ids in [0, vocab_size).
            targets: Optional (B, T) long tensor of next-token targets.

        Returns:
            logits: (B, T, vocab_size) float tensor.
            losses: LossDict with load_balance, z_loss, total_loss, and
                (when targets given) ce_loss.
        """
        if idx.dim() != 2:
            raise ValueError(
                f"Expected 2D (B, T) idx, got shape {tuple(idx.shape)}"
            )
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.config.block_size}"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match idx shape "
                f"{tuple(idx.shape)}"
            )

        x = self.embed_drop(self.token_embed(idx))

        # Accumulate aux losses across layers on the correct device/dtype.
        device = x.device
        load_balance = torch.zeros((), device=device, dtype=torch.float32)
        z_loss = torch.zeros((), device=device, dtype=torch.float32)

        for block in self.blocks:
            x, lb, zl = block(x)
            load_balance = load_balance + lb
            z_loss = z_loss + zl

        x = self.final_norm(x)
        logits = self.lm_head(x)

        losses = self._build_loss_dict(
            logits=logits,
            targets=targets,
            load_balance=load_balance,
            z_loss=z_loss,
        )
        return logits, losses

    # ---------------------------------------------------------------- losses

    def _build_loss_dict(
        self,
        logits: Tensor,
        targets: Tensor | None,
        load_balance: Tensor,
        z_loss: Tensor,
    ) -> LossDict:
        alpha = self.config.load_balance_coef
        beta = self.config.z_loss_coef

        out: LossDict = {
            "load_balance": load_balance,
            "z_loss": z_loss,
        }
        if targets is None:
            total = alpha * load_balance + beta * z_loss
            out["total_loss"] = total
            return out

        B, T, V = logits.shape
        ce = F.cross_entropy(
            logits.reshape(B * T, V),
            targets.reshape(B * T),
        )
        out["ce_loss"] = ce
        out["total_loss"] = ce + alpha * load_balance + beta * z_loss
        return out
