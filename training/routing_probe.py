"""Routing probe: capture router probabilities and top-k assignments during forward.

The MoEModel does not expose routing directly; it returns (logits, loss_dict).
We install forward hooks on each TopKRouter so every forward pass stores the
latest `gates` (B*T, top_k), `indices` (B*T, top_k), and `probs_full` (B*T, E).

Used by:
    - train.py for expert-utilization logging
    - UI for live routing visualization
    - benchmarks/expert_specialization.py for domain-routing distributions

The probe installs hooks on an existing model and returns a disposable context
object that owns cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from mosaic.router import TopKRouter


@dataclass
class LayerRouting:
    """One MoE layer's routing state for the most recent forward."""

    gates: Optional[Tensor] = None       # (N, top_k) softmax over top-k
    indices: Optional[Tensor] = None     # (N, top_k) expert ids
    probs_full: Optional[Tensor] = None  # (N, n_experts) softmax over all


class RoutingProbe:
    """Install forward hooks on every TopKRouter in a model.

    Usage:
        probe = RoutingProbe(model)
        logits, loss = model(idx, targets=y)
        for i, layer in enumerate(probe.layers):
            print(layer.probs_full.shape)
        probe.close()
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self._handles: list = []
        self.layers: List[LayerRouting] = []
        self.n_experts: int = 0

        for module in model.modules():
            if isinstance(module, TopKRouter):
                self.n_experts = module.n_experts
                layer_state = LayerRouting()
                self.layers.append(layer_state)
                handle = module.register_forward_hook(self._make_hook(layer_state, module))
                self._handles.append(handle)

    def _make_hook(self, layer_state: LayerRouting, router: TopKRouter):
        def hook(_module, inputs, output):
            gates, indices, _aux = output
            x = inputs[0]
            # Recompute probs_full for UI / specialization (cheap: logits are local).
            with torch.no_grad():
                logits = router.gate(x)
                probs_full = F.softmax(logits.float(), dim=-1)
            layer_state.gates = gates.detach()
            layer_state.indices = indices.detach()
            layer_state.probs_full = probs_full.detach()
        return hook

    def expert_utilization(self) -> list[float]:
        """Fraction of probability mass per expert, averaged across all layers and tokens."""
        if not self.layers or self.layers[0].probs_full is None:
            return [0.0] * max(self.n_experts, 1)
        accum = torch.zeros(self.n_experts, dtype=torch.float32)
        total = 0
        for layer in self.layers:
            if layer.probs_full is None:
                continue
            accum = accum + layer.probs_full.detach().cpu().float().sum(dim=0)
            total += layer.probs_full.shape[0]
        if total == 0:
            return [0.0] * self.n_experts
        return (accum / total).tolist()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self) -> "RoutingProbe":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
