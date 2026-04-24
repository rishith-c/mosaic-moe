"""Tests for the full MoEModel: forward pass, loss dict, weight tying."""

from __future__ import annotations

import torch

from mosaic.config import MOSAIC_NANO, MoEConfig
from mosaic.model import MoEModel


def _tiny_cfg() -> MoEConfig:
    # A tiny but faithful config: everything wired up, fast to test.
    return MoEConfig(
        vocab_size=64,
        d_model=32,
        n_layer=2,
        n_head=4,
        block_size=16,
        n_experts=4,
        top_k=2,
        capacity_factor=1.25,
        load_balance_coef=0.01,
        z_loss_coef=1e-3,
        dropout=0.0,
    )


def test_forward_logits_shape_no_targets() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, losses = model(idx)

    assert logits.shape == (2, 8, cfg.vocab_size)
    # No targets -> no ce_loss key.
    assert "ce_loss" not in losses
    assert "load_balance" in losses
    assert "z_loss" in losses
    assert "total_loss" in losses


def test_forward_with_targets_produces_ce_loss() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    tgt = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, losses = model(idx, targets=tgt)

    assert logits.shape == (2, 8, cfg.vocab_size)
    assert "ce_loss" in losses
    assert float(losses["ce_loss"]) > 0.0
    assert torch.isfinite(losses["total_loss"])


def test_aux_losses_positive_floats() -> None:
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    _, losses = model(idx)

    assert float(losses["load_balance"]) > 0.0
    assert float(losses["z_loss"]) > 0.0


def test_weight_tying() -> None:
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    assert model.lm_head.weight.data_ptr() == model.token_embed.weight.data_ptr()


def test_total_loss_is_weighted_sum() -> None:
    torch.manual_seed(3)
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    tgt = torch.randint(0, cfg.vocab_size, (1, 4))
    _, losses = model(idx, targets=tgt)

    expected = (
        losses["ce_loss"]
        + cfg.load_balance_coef * losses["load_balance"]
        + cfg.z_loss_coef * losses["z_loss"]
    )
    assert torch.allclose(losses["total_loss"], expected, atol=1e-6)


def test_backward_pass_runs() -> None:
    torch.manual_seed(4)
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    tgt = torch.randint(0, cfg.vocab_size, (2, 8))
    _, losses = model(idx, targets=tgt)
    losses["total_loss"].backward()

    # At least one block's expert gate should have a gradient now.
    grad = model.blocks[0].moe.router.gate.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()


def test_sequence_length_validation() -> None:
    cfg = _tiny_cfg()
    model = MoEModel(cfg)
    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1))
    try:
        model(too_long)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for sequence longer than block_size")


def test_nano_preset_instantiates() -> None:
    # Tiny smoke test: the shipped MOSAIC_NANO preset should work end to end.
    model = MoEModel(MOSAIC_NANO)
    idx = torch.randint(0, MOSAIC_NANO.vocab_size, (1, 8))
    logits, losses = model(idx)
    assert logits.shape == (1, 8, MOSAIC_NANO.vocab_size)
    assert torch.isfinite(losses["total_loss"])
