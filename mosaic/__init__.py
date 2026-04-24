"""MOSAIC: a hand-rolled Mixture-of-Experts transformer in PyTorch.

Public API:
    MoEConfig, MOSAIC_NANO, MOSAIC_SMALL  - configuration.
    Expert, default_d_ff                  - per-expert SwiGLU FFN.
    TopKRouter                            - top-k gating with aux losses.
    MoELayer                              - full sparse MoE feed-forward layer.
    MoEModel                              - decoder-only transformer.
"""

from __future__ import annotations

from mosaic.config import MOSAIC_NANO, MOSAIC_SMALL, MoEConfig
from mosaic.expert import Expert, default_d_ff
from mosaic.moe_layer import MoELayer
from mosaic.model import MoEModel
from mosaic.router import TopKRouter

__all__ = [
    "MOSAIC_NANO",
    "MOSAIC_SMALL",
    "MoEConfig",
    "Expert",
    "default_d_ff",
    "TopKRouter",
    "MoELayer",
    "MoEModel",
]
