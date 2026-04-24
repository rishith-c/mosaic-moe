"""Tests for the per-expert SwiGLU FFN."""

from __future__ import annotations

import pytest
import torch

from mosaic.expert import Expert, default_d_ff


def test_expert_output_shape_preserved() -> None:
    torch.manual_seed(0)
    expert = Expert(d_model=32, d_ff=96)
    x = torch.randn(4, 8, 32)
    y = expert(x)
    assert y.shape == x.shape


def test_expert_flat_input() -> None:
    torch.manual_seed(0)
    expert = Expert(d_model=16, d_ff=64)
    x = torch.randn(10, 16)
    y = expert(x)
    assert y.shape == x.shape


def test_expert_rejects_wrong_dim() -> None:
    expert = Expert(d_model=32, d_ff=64)
    x = torch.randn(4, 16)  # wrong last dim
    with pytest.raises(ValueError):
        expert(x)


def test_default_d_ff_is_multiple_of_64() -> None:
    for d in (64, 96, 128, 256, 512):
        assert default_d_ff(d) % 64 == 0
        assert default_d_ff(d) >= (8 * d) // 3


def test_default_d_ff_validates() -> None:
    with pytest.raises(ValueError):
        default_d_ff(0)
    with pytest.raises(ValueError):
        default_d_ff(64, multiple_of=0)
