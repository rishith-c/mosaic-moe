"""Sliding-window batching for language model training.

Given a flat 1D tensor of token ids, each batch draws random windows of
block_size+1 tokens. The input is x[:T], target is x[1:T+1] - standard LM shift.
"""

from __future__ import annotations

import torch
from torch import Tensor


def make_splits(
    tokens: list[int], val_frac: float = 0.1
) -> tuple[Tensor, Tensor]:
    """Split a token id list into (train, val) 1-D LongTensors.

    Immutable: returns new tensors, never slices/views that alias input memory.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    n = len(tokens)
    if n < 8:
        raise ValueError(f"need at least 8 tokens, got {n}")
    split = int(n * (1.0 - val_frac))
    t = torch.tensor(tokens, dtype=torch.long)
    return t[:split].clone(), t[split:].clone()


def sample_batch(
    data: Tensor, batch_size: int, block_size: int, device: torch.device | str
) -> tuple[Tensor, Tensor]:
    """Draw `batch_size` random windows of length `block_size` from `data`.

    Returns (x, y) with x, y shape (batch_size, block_size), both on `device`.
    """
    if data.ndim != 1:
        raise ValueError(f"expected 1D token tensor, got shape {tuple(data.shape)}")
    max_start = data.size(0) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"data too small for block_size={block_size}: len={data.size(0)}"
        )
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts.tolist()])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts.tolist()])
    return x.to(device), y.to(device)
