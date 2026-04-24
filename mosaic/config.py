"""MOSAIC configuration.

Hyperparameters for a Mixture-of-Experts decoder-only transformer.
Immutable (frozen) dataclass; construct new instances to change values.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MoEConfig:
    """Configuration for a MOSAIC MoE transformer.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        d_model: Hidden size of the residual stream.
        n_layer: Number of transformer blocks.
        n_head: Number of attention heads per block.
        block_size: Maximum sequence length supported by RoPE / causal mask.
        n_experts: Number of experts per MoE layer.
        top_k: Number of experts each token is routed to (Mixtral uses 2).
        capacity_factor: Multiplier on uniform-share capacity per expert.
            Real capacity = ceil(capacity_factor * (B*T) / n_experts).
            Tokens beyond capacity are dropped (pass through residual).
            Use math.inf to disable capacity-based dropping entirely.
        load_balance_coef: alpha in L_balance = alpha * n_experts * sum_e f_e * P_e.
        z_loss_coef: beta in L_z = beta * mean((logsumexp(router_logits))^2).
        dropout: Residual / attention dropout probability.
        rope_base: Base frequency for rotary positional embeddings (LLaMA uses 10000).
    """

    vocab_size: int
    d_model: int
    n_layer: int
    n_head: int
    block_size: int
    n_experts: int = 8
    top_k: int = 2
    capacity_factor: float = 1.25
    load_balance_coef: float = 0.01
    z_loss_coef: float = 1e-3
    dropout: float = 0.1
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        # Validate at construction. Fail fast, fail loud.
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_experts <= 0:
            raise ValueError(f"n_experts must be positive, got {self.n_experts}")
        if self.top_k <= 0 or self.top_k > self.n_experts:
            raise ValueError(
                f"top_k must be in [1, n_experts], got top_k={self.top_k}, "
                f"n_experts={self.n_experts}"
            )
        if self.capacity_factor <= 0.0:
            raise ValueError(
                f"capacity_factor must be positive, got {self.capacity_factor}"
            )
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")


# Teaching-scale presets. Small enough to train on a laptop CPU/MPS.

MOSAIC_NANO: MoEConfig = MoEConfig(
    vocab_size=32_000,
    d_model=96,
    n_layer=2,
    n_head=4,
    block_size=128,
    n_experts=4,
    top_k=2,
    capacity_factor=1.25,
    load_balance_coef=0.01,
    z_loss_coef=1e-3,
    dropout=0.1,
)


MOSAIC_SMALL: MoEConfig = MoEConfig(
    vocab_size=32_000,
    d_model=128,
    n_layer=4,
    n_head=4,
    block_size=256,
    n_experts=8,
    top_k=2,
    capacity_factor=1.25,
    load_balance_coef=0.01,
    z_loss_coef=1e-3,
    dropout=0.1,
)
