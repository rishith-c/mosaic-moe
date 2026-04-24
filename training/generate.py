"""Sampling for a trained MoEModel.

Kept separate from the model itself so the model file stays minimal. Supports
temperature, top-k, and top-p (nucleus) filtering with standard semantics.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def _filter_top_k(logits: Tensor, top_k: int) -> Tensor:
    """Mask all logits outside the top-k to -inf. Returns a NEW tensor."""
    k = min(top_k, logits.size(-1))
    v, _ = torch.topk(logits, k)
    thresh = v[..., -1:].expand_as(logits)
    return logits.masked_fill(logits < thresh, float("-inf"))


def _filter_top_p(logits: Tensor, top_p: float) -> Tensor:
    """Nucleus filter: keep the smallest prefix whose cum-prob exceeds top_p."""
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove_sorted = cum > top_p
    # Always keep the top-1 token.
    remove_sorted[..., 0] = False
    # Scatter back to original positions.
    remove = torch.zeros_like(remove_sorted)
    remove.scatter_(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    idx: Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> Tensor:
    """Sample `max_new_tokens` tokens from `model`.

    Args:
        model: MoEModel (or anything with .config.block_size and __call__).
        idx: (B, T) long tensor prompt ids.
        max_new_tokens: how many new tokens to append.
        temperature: >0. Lower -> more deterministic. 0 is not allowed; use 1e-6 for greedy.
        top_k: optional top-k filter applied before sampling.
        top_p: optional nucleus filter applied after top-k.

    Returns:
        (B, T + max_new_tokens) long tensor.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    was_training = model.training
    model.eval()
    try:
        block_size = model.config.block_size
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = model(idx_cond)
            next_logits = logits[:, -1, :] / temperature
            if top_k is not None and top_k > 0:
                next_logits = _filter_top_k(next_logits, top_k)
            if top_p is not None and 0.0 < top_p < 1.0:
                next_logits = _filter_top_p(next_logits, top_p)
            probs = F.softmax(next_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
    finally:
        if was_training:
            model.train()
    return idx
