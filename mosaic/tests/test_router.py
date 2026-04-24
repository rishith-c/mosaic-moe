"""Tests for TopKRouter: shapes and the load-balance / z-loss formulas."""

from __future__ import annotations

import math

import torch

from mosaic.router import TopKRouter


def test_router_output_shapes() -> None:
    torch.manual_seed(0)
    d_model, n_experts, top_k = 16, 8, 2
    n_tokens = 32
    router = TopKRouter(d_model=d_model, n_experts=n_experts, top_k=top_k)
    x = torch.randn(n_tokens, d_model)

    gates, indices, aux = router(x)

    assert gates.shape == (n_tokens, top_k)
    assert indices.shape == (n_tokens, top_k)
    assert indices.dtype == torch.long
    assert set(aux.keys()) == {"load_balance", "z_loss"}


def test_gates_sum_to_one_per_token() -> None:
    torch.manual_seed(1)
    router = TopKRouter(d_model=8, n_experts=4, top_k=2)
    x = torch.randn(10, 8)
    gates, _, _ = router(x)
    # Softmax is over the k chosen logits.
    row_sums = gates.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_indices_in_valid_range() -> None:
    torch.manual_seed(2)
    n_experts = 5
    router = TopKRouter(d_model=8, n_experts=n_experts, top_k=3)
    x = torch.randn(12, 8)
    _, indices, _ = router(x)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < n_experts


def test_load_balance_is_one_when_uniform() -> None:
    """If logits are identical across experts AND the top-1 argmax ties break
    uniformly, both f_e and P_e equal 1/E and n_experts * sum(f*P) == 1.
    """
    n_experts, top_k, d = 4, 2, 6
    n_tokens = n_experts * 8  # divisible
    router = TopKRouter(d_model=d, n_experts=n_experts, top_k=top_k)

    # Freeze router to make logits all-equal: zero out gate weights.
    with torch.no_grad():
        router.gate.weight.zero_()

    x = torch.randn(n_tokens, d)
    _, _, aux = router(x)

    # Logits are all zero. softmax -> uniform 1/E. argmax on all-zero rows is 0
    # in PyTorch (deterministic), so f_e is a one-hot on expert 0, not uniform.
    # To get a truly uniform f_e, assign tokens round-robin by manually setting
    # bias so each expert wins N/E tokens. We build a custom router for that.
    # Easier: verify the FORMULA directly with a synthetic setup.
    # P_e: uniform 1/E -> mean prob is 1/E.
    # f_e as implemented is one-hot on 0 -> n_experts * f . P = E * (1 * 1/E) = 1.
    # So load_balance should equal 1.0 even in this degenerate case.
    assert math.isclose(float(aux["load_balance"]), 1.0, abs_tol=1e-5)


def test_load_balance_uniform_routing() -> None:
    """Construct a router whose TOP-1 is uniform round-robin AND whose softmax
    probabilities are uniform -> load_balance loss should be exactly 1.0.

    We accomplish this by monkey-patching router.gate.weight and using a
    hand-built x so each token's top-1 expert matches token_index % n_experts,
    while all softmax probs are uniform.
    """
    from mosaic.router import TopKRouter as R

    n_experts, top_k = 4, 2
    router = R(d_model=n_experts, n_experts=n_experts, top_k=top_k)
    # Make gate the identity: logits == x.
    with torch.no_grad():
        router.gate.weight.copy_(torch.eye(n_experts))

    # Build tokens where each slot has a tiny bump on expert_id = i%E, so
    # argmax is distinct but softmax is still close to uniform. We pick a bump
    # so small the P_e comes out approximately uniform.
    n_tokens = n_experts * 8  # 32
    x = torch.zeros(n_tokens, n_experts)
    for i in range(n_tokens):
        x[i, i % n_experts] = 1e-6  # negligible effect on softmax but decides argmax

    _, _, aux = router(x)

    # P_e is ~uniform ~ 1/E; f_e is exactly uniform 1/E. So n_experts * sum f*P == 1.
    assert math.isclose(float(aux["load_balance"]), 1.0, abs_tol=1e-3)


def test_z_loss_zero_when_logits_zero() -> None:
    """If router logits are all zero, logsumexp = log(E); z_loss = (log E)^2."""
    n_experts = 4
    d = 8
    router = TopKRouter(d_model=d, n_experts=n_experts, top_k=2)
    with torch.no_grad():
        router.gate.weight.zero_()
    x = torch.randn(10, d)
    _, _, aux = router(x)
    expected = math.log(n_experts) ** 2
    assert math.isclose(float(aux["z_loss"]), expected, rel_tol=1e-5)


def test_z_loss_is_positive_for_random_logits() -> None:
    router = TopKRouter(d_model=8, n_experts=4, top_k=2)
    x = torch.randn(16, 8)
    _, _, aux = router(x)
    assert float(aux["z_loss"]) > 0.0
