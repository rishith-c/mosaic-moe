"""Top-k router for Mixture-of-Experts.

Returns per-token gating weights and expert indices, plus the two auxiliary
losses that keep routing healthy:

1. Load-balance loss (Shazeer et al., 2017, Switch Transformer eq. 4):
       L_balance = alpha * n_experts * sum_e f_e * P_e
   where
       f_e = fraction of tokens for which expert e is the argmax (top-1),
       P_e = mean router softmax probability assigned to expert e.
   Both sum to 1 over e; the product sum is minimized (= 1/n_experts) when
   routing is uniform, so multiplying by n_experts gives a min of 1.

2. Router z-loss (Zoph et al., "ST-MoE" 2022, eq. 5):
       L_z = beta * mean_t ( logsumexp_e(logits_{t,e}) )^2
   Penalizes large logits to keep the softmax numerically stable.

Softmax is applied ONLY over the k selected logits, not over all E, so gates
sum to 1 per token across its chosen experts (standard Mixtral behavior).
"""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RouterAuxLosses(TypedDict):
    """Auxiliary losses produced by the router for a single MoE layer."""

    load_balance: Tensor
    z_loss: Tensor


class TopKRouter(nn.Module):
    """Noisy-free top-k router: linear projection then top-k softmax.

    Args:
        d_model: Input hidden size.
        n_experts: Total number of experts.
        top_k: Number of experts per token.
    """

    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        if top_k <= 0 or top_k > n_experts:
            raise ValueError(
                f"top_k must be in [1, n_experts], got top_k={top_k}, "
                f"n_experts={n_experts}"
            )
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k

        # No bias; following Switch / Mixtral.
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)

    def forward(
        self, x: Tensor
    ) -> tuple[Tensor, Tensor, RouterAuxLosses]:
        """Route each token to top_k experts.

        Args:
            x: Tensor of shape (N, d_model) where N = B*T (tokens flattened).

        Returns:
            gates: Tensor of shape (N, top_k) with softmax weights that sum to 1
                per token over its selected experts.
            indices: Long tensor of shape (N, top_k) with expert ids in [0, E).
            aux: Dict with keys:
                - 'load_balance': scalar tensor, the balance loss for this layer
                  (already multiplied by n_experts; caller applies alpha).
                - 'z_loss': scalar tensor, mean of logsumexp(logits)^2
                  (caller applies beta).
        """
        if x.dim() != 2:
            raise ValueError(
                f"Expected 2D (N, d_model) input, got shape {tuple(x.shape)}"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dim {self.d_model}, got {x.shape[-1]}"
            )

        # (N, E) raw router logits.
        logits: Tensor = self.gate(x)

        # Probabilities over ALL experts (for load-balance stats only).
        # Use float32 to be MPS-safe, even if logits were cast elsewhere.
        probs_full: Tensor = F.softmax(logits.float(), dim=-1)

        # Top-k logits per token, then softmax over those k only.
        top_logits, top_indices = logits.topk(self.top_k, dim=-1)
        gates: Tensor = F.softmax(top_logits.float(), dim=-1)

        aux = self._aux_losses(logits=logits, probs_full=probs_full)
        return gates, top_indices, aux

    # ------------------------------------------------------------------ aux

    def _aux_losses(
        self, logits: Tensor, probs_full: Tensor
    ) -> RouterAuxLosses:
        """Compute load-balance and z-loss for this batch of router logits.

        Args:
            logits: (N, E) raw gating logits.
            probs_full: (N, E) softmax over all E experts.

        Returns:
            Dict with `load_balance` and `z_loss` scalar tensors.
        """
        n_tokens = logits.shape[0]
        n_experts = self.n_experts

        # f_e: fraction of tokens whose TOP-1 expert is e.  Shape (E,).
        top1 = logits.argmax(dim=-1)  # (N,)
        # one-hot in float32 to safely average on MPS.
        top1_onehot = F.one_hot(top1, num_classes=n_experts).to(
            dtype=torch.float32
        )
        f_e: Tensor = top1_onehot.mean(dim=0)  # (E,)

        # P_e: mean softmax probability over tokens.  Shape (E,).
        P_e: Tensor = probs_full.mean(dim=0)  # (E,)

        # L_balance = n_experts * sum_e (f_e * P_e).  Scalar.
        # Note: we include the n_experts factor here so the minimum is 1.0.
        # The outer coefficient alpha is applied by the caller.
        load_balance = n_experts * torch.sum(f_e * P_e)

        # Router z-loss: mean over tokens of (logsumexp)^2.
        # Using the raw logits; this is Zoph et al. (2022) eq. 5 up to a 1/N
        # which is absorbed into the mean.
        if n_tokens == 0:
            z_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        else:
            lse = torch.logsumexp(logits.float(), dim=-1)  # (N,)
            z_loss = torch.mean(lse * lse)

        return {"load_balance": load_balance, "z_loss": z_loss}
