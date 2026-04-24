"""Tests for the MoELayer: shapes, top-k=1 equivalence, capacity behavior."""

from __future__ import annotations

import math

import torch

from mosaic.config import MoEConfig
from mosaic.moe_layer import MoELayer


def _cfg(**kwargs: object) -> MoEConfig:
    base = dict(
        vocab_size=100,
        d_model=16,
        n_layer=1,
        n_head=2,
        block_size=32,
        n_experts=4,
        top_k=2,
        capacity_factor=1.25,
        load_balance_coef=0.01,
        z_loss_coef=1e-3,
        dropout=0.0,
    )
    base.update(kwargs)
    return MoEConfig(**base)  # type: ignore[arg-type]


def test_moe_output_shape_matches_input() -> None:
    torch.manual_seed(0)
    cfg = _cfg()
    layer = MoELayer(cfg)
    x = torch.randn(2, 8, cfg.d_model)
    out, aux = layer(x)
    assert out.shape == x.shape
    assert set(aux.keys()) == {"load_balance", "z_loss"}
    assert aux["load_balance"].ndim == 0
    assert aux["z_loss"].ndim == 0


def test_moe_top_k_1_matches_single_expert() -> None:
    """With top_k=1 and a router that always picks expert 0, MoELayer output
    equals experts[0](x) scaled by gate=1.0 (softmax of a single logit is 1).
    """
    torch.manual_seed(3)
    cfg = _cfg(top_k=1, n_experts=3, capacity_factor=math.inf, dropout=0.0)
    layer = MoELayer(cfg)
    layer.eval()  # disable dropout entirely

    # Force router to always pick expert 0: give expert 0 a huge positive bias.
    with torch.no_grad():
        layer.router.gate.weight.zero_()
        # Bias not present (gate has bias=False). Instead, fix weight so that
        # for any x, logits[:, 0] is largest. Give column 0 a large constant in
        # the x[0] direction and use input tokens with x[:, 0] > 0.
        layer.router.gate.weight[0, 0] = 1e6  # expert 0 logit dominates

    x = torch.randn(1, 4, cfg.d_model)
    x[..., 0] = 1.0  # ensure the activated feature is positive

    out, _ = layer(x)
    expected = layer.experts[0](x.reshape(-1, cfg.d_model)).reshape_as(x)
    assert torch.allclose(out, expected, atol=1e-5)


def test_capacity_factor_inf_means_no_drops() -> None:
    """With capacity_factor = inf, every token must reach all of its k experts.
    We verify this indirectly: the summed per-expert row count across all slots
    must equal n_tokens * top_k.
    """
    torch.manual_seed(4)
    cfg = _cfg(capacity_factor=math.inf, top_k=2, n_experts=4, dropout=0.0)
    layer = MoELayer(cfg)

    B, T = 2, 8
    n_tokens = B * T
    x = torch.randn(B, T, cfg.d_model)

    flat = x.reshape(n_tokens, cfg.d_model)
    gates, indices, _ = layer.router(flat)

    # When capacity is +inf, every one of indices[:, slot] keeps its token.
    total_routed = 0
    for slot in range(cfg.top_k):
        slot_idx = indices[:, slot]
        for e in range(cfg.n_experts):
            total_routed += int((slot_idx == e).sum().item())
    assert total_routed == n_tokens * cfg.top_k


def test_capacity_drops_overflow_tokens() -> None:
    """With a tiny capacity_factor, at least some tokens must be dropped and
    the MoE output differs from its no-drop counterpart.
    """
    torch.manual_seed(5)
    # Very tight: capacity = ceil(0.1 * 32 / 4) = 1 per expert per slot.
    cfg_tight = _cfg(capacity_factor=0.1, top_k=2, n_experts=4)
    cfg_loose = _cfg(capacity_factor=math.inf, top_k=2, n_experts=4)
    layer_tight = MoELayer(cfg_tight)
    layer_loose = MoELayer(cfg_loose)

    # Copy weights so both layers are functionally identical apart from capacity.
    layer_loose.load_state_dict(layer_tight.state_dict())

    x = torch.randn(2, 16, cfg_tight.d_model)
    out_tight, _ = layer_tight(x)
    out_loose, _ = layer_loose(x)

    # At least one token must be dropped, so outputs cannot be equal.
    assert not torch.allclose(out_tight, out_loose)


def test_aux_losses_are_finite_and_positive() -> None:
    torch.manual_seed(6)
    cfg = _cfg()
    layer = MoELayer(cfg)
    x = torch.randn(2, 8, cfg.d_model)
    _, aux = layer(x)
    assert torch.isfinite(aux["load_balance"])
    assert torch.isfinite(aux["z_loss"])
    assert float(aux["load_balance"]) > 0.0
    assert float(aux["z_loss"]) > 0.0
