"""A single MoE expert: LLaMA-style SwiGLU feed-forward network.

SwiGLU(x) = (silu(x W1) * (x W3)) W2

Reference:
    Shazeer, "GLU Variants Improve Transformer" (2020).
    Mixtral / LLaMA use this exact block as the per-expert FFN.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Expert(nn.Module):
    """SwiGLU feed-forward network used as a single MoE expert.

    Args:
        d_model: Input/output hidden dimension.
        d_ff: Inner expansion dimension. LLaMA typically uses ~(8/3) * d_model
            rounded to a multiple of 64, but callers are free to pick any value.
        dropout: Dropout applied on the output projection.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")

        self.d_model = d_model
        self.d_ff = d_ff

        # Three projections matching LLaMA's SwiGLU naming:
        #   w1: gate projection (activated by SiLU)
        #   w3: value projection (gated by w1's activation)
        #   w2: output projection back to d_model
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        # Standard GPT-2 / LLaMA init: normal(0, 0.02). Immutable tensors.
        nn.init.normal_(self.w1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w3.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w2.weight, mean=0.0, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        """Apply SwiGLU to x.

        Args:
            x: Tensor of shape (..., d_model).

        Returns:
            Tensor of shape (..., d_model).
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dim {self.d_model}, got {x.shape[-1]} (shape={tuple(x.shape)})"
            )
        gated = F.silu(self.w1(x)) * self.w3(x)
        out = self.w2(gated)
        return self.dropout(out)


def default_d_ff(d_model: int, multiple_of: int = 64) -> int:
    """LLaMA-style default inner dimension: round (8/3)*d_model up to `multiple_of`.

    Args:
        d_model: Hidden size.
        multiple_of: Alignment (64 is common for good GEMM shapes).

    Returns:
        An int d_ff >= (8/3) * d_model, divisible by multiple_of.
    """
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")
    if multiple_of <= 0:
        raise ValueError(f"multiple_of must be positive, got {multiple_of}")
    raw = int((8 * d_model) // 3)
    # Round up to multiple_of.
    return ((raw + multiple_of - 1) // multiple_of) * multiple_of
