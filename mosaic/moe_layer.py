"""MoE layer: dispatch tokens to top-k experts and combine their outputs.

Algorithm (per forward call):

1. Flatten input (B, T, d) -> (N, d) with N = B*T.
2. Router returns gates (N, k), indices (N, k), aux losses.
3. For each of the k slots, group the N tokens by expert id, truncate each
   group to the per-expert capacity, run that expert on the grouped rows, and
   scatter-add (weight * expert_output) into the (N, d) output buffer.
4. Reshape back to (B, T, d).

Capacity per expert per forward call:
    capacity = ceil(capacity_factor * N / n_experts)  [or inf for no-drop]

Tokens above capacity are dropped; their contribution to the MoE output is
zero. Because the block wraps this layer with a residual connection, dropped
tokens simply pass through unchanged.
"""

from __future__ import annotations

import math
from typing import TypedDict

import torch
import torch.nn as nn
from torch import Tensor

from .config import MoEConfig
from .expert import Expert, default_d_ff
from .router import RouterAuxLosses, TopKRouter


class MoEAuxLosses(TypedDict):
    """Aux losses surfaced from a single MoE layer."""

    load_balance: Tensor
    z_loss: Tensor


class MoELayer(nn.Module):
    """Sparse MoE feed-forward layer with top-k routing and capacity truncation.

    Args:
        config: MoEConfig driving hidden size, expert count, top-k, etc.
        d_ff: Optional override for the per-expert inner dimension. Defaults to
            LLaMA's (8/3)*d_model rounded up to a multiple of 64.
    """

    def __init__(self, config: MoEConfig, d_ff: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.d_model = config.d_model
        self.capacity_factor = config.capacity_factor

        inner = d_ff if d_ff is not None else default_d_ff(config.d_model)
        self.experts = nn.ModuleList(
            [
                Expert(d_model=config.d_model, d_ff=inner, dropout=config.dropout)
                for _ in range(config.n_experts)
            ]
        )
        self.router = TopKRouter(
            d_model=config.d_model,
            n_experts=config.n_experts,
            top_k=config.top_k,
        )

    # ------------------------------------------------------------------ API

    def forward(self, x: Tensor) -> tuple[Tensor, MoEAuxLosses]:
        """Route and combine.

        Args:
            x: Tensor of shape (B, T, d_model).

        Returns:
            out: Tensor of shape (B, T, d_model).
            aux: Dict with `load_balance` and `z_loss` scalar tensors.
        """
        if x.dim() != 3:
            raise ValueError(
                f"Expected 3D (B, T, d) input, got shape {tuple(x.shape)}"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dim {self.d_model}, got {x.shape[-1]}"
            )

        B, T, d = x.shape
        n_tokens = B * T
        flat = x.reshape(n_tokens, d)

        gates, indices, router_aux = self.router(flat)

        capacity = self._compute_capacity(n_tokens=n_tokens)
        combined = self._dispatch_and_combine(
            flat=flat, gates=gates, indices=indices, capacity=capacity
        )

        out = combined.reshape(B, T, d)
        aux: MoEAuxLosses = {
            "load_balance": router_aux["load_balance"],
            "z_loss": router_aux["z_loss"],
        }
        return out, aux

    # -------------------------------------------------------- dispatch core

    def _compute_capacity(self, n_tokens: int) -> int | None:
        """Per-expert token capacity for this forward call.

        Returns:
            int capacity, or None when capacity_factor is +inf (no drops).
        """
        if math.isinf(self.capacity_factor):
            return None
        # ceil(capacity_factor * n_tokens / n_experts)
        cap = math.ceil(self.capacity_factor * n_tokens / self.n_experts)
        # Always allow at least 1 slot per expert so the indexing stays well
        # defined when n_tokens is small.
        return max(1, int(cap))

    def _dispatch_and_combine(
        self,
        flat: Tensor,
        gates: Tensor,
        indices: Tensor,
        capacity: int | None,
    ) -> Tensor:
        """Run each expert on its assigned tokens and scatter-add results.

        Args:
            flat: (N, d) token features.
            gates: (N, k) softmax weights over the k chosen experts.
            indices: (N, k) expert ids.
            capacity: Max tokens per expert, or None to disable dropping.

        Returns:
            (N, d) tensor, equal to sum over k slots of gate * expert(token),
            with dropped tokens contributing zero.
        """
        n_tokens, d = flat.shape
        k = indices.shape[-1]
        out = torch.zeros_like(flat)

        # Iterate once per routing slot (k), once per expert (E).  k is small
        # (typically 2) and E is modest for teaching scale, so this is clear
        # and correct. For production scale, fuse into a grouped-GEMM kernel.
        for slot in range(k):
            slot_indices = indices[:, slot]  # (N,) expert id for this slot
            slot_gates = gates[:, slot]  # (N,) weight for this slot

            for expert_id in range(self.n_experts):
                # Token positions routed to this expert through this slot.
                mask = slot_indices == expert_id
                if not torch.any(mask):
                    continue
                token_positions = torch.nonzero(mask, as_tuple=False).squeeze(-1)

                # Capacity truncation: keep the first `capacity` tokens in the
                # natural token order (deterministic, matches Switch).
                if capacity is not None and token_positions.numel() > capacity:
                    token_positions = token_positions[:capacity]

                if token_positions.numel() == 0:
                    continue

                expert_input = flat.index_select(0, token_positions)  # (n_e, d)
                expert_output = self.experts[expert_id](expert_input)  # (n_e, d)
                weights = slot_gates.index_select(0, token_positions).unsqueeze(-1)
                weighted = expert_output * weights.to(expert_output.dtype)

                out = out.index_add(0, token_positions, weighted)

        return out
