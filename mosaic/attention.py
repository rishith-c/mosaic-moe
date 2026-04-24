"""Causal multi-head attention with rotary position embeddings.

Thin wrapper around torch.nn.functional.scaled_dot_product_attention with
LLaMA-style rotary embeddings applied to q and k.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import MoEConfig


def _build_rope_cache(
    head_dim: int, max_seq_len: int, base: float, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Precompute cos/sin tables for RoPE.

    Args:
        head_dim: Per-head dimension; must be even.
        max_seq_len: Longest sequence that will be rotated.
        base: RoPE base (10000 in the original paper / LLaMA).
        device: Device for the cache tensors.

    Returns:
        (cos, sin), each shaped (max_seq_len, head_dim), float32.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half = head_dim // 2
    # theta_i = base^(-2i / head_dim), i in [0, half)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # (T, half)
    # Duplicate along the last dim to match (..., head_dim) after interleave.
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: Tensor) -> Tensor:
    """Rotate the two halves of the last dim: [a, b] -> [-b, a]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Apply RoPE to q and k in-shape.

    q, k: (B, H, T, D). cos, sin: (T, D). Output matches q/k shape and dtype.
    """
    # Broadcast cos/sin to (1, 1, T, D).
    cos_b = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)
    sin_b = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE.

    Uses F.scaled_dot_product_attention which picks the best available kernel
    (including a naive math fallback on MPS).
    """

    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        if config.d_model % config.n_head != 0:
            raise ValueError(
                f"d_model ({config.d_model}) must be divisible by n_head "
                f"({config.n_head})"
            )
        self.d_model = config.d_model
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.dropout_p = config.dropout
        self.block_size = config.block_size

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_drop = nn.Dropout(config.dropout)

        nn.init.normal_(self.qkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

        cos, sin = _build_rope_cache(
            head_dim=self.head_dim,
            max_seq_len=config.block_size,
            base=config.rope_base,
            device=torch.device("cpu"),
        )
        # Non-persistent buffers: recomputed if block_size changes; they move
        # with .to(device) automatically.
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Causal self-attention over (B, T, d_model)."""
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D (B, T, d) input, got shape {tuple(x.shape)}"
            )
        B, T, _ = x.shape
        if T > self.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.block_size}"
            )

        qkv = self.qkv(x)  # (B, T, 3d)
        q, k, v = qkv.chunk(3, dim=-1)

        # Split heads: (B, T, d) -> (B, H, T, D)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q, k = _apply_rope(q, k, cos, sin)

        # Scaled dot-product attention with causal mask.
        # Dropout only active in training mode per PyTorch semantics.
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        # Merge heads back: (B, H, T, D) -> (B, T, d)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.resid_drop(self.proj(attn_out))
