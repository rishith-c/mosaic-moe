"""Learning rate schedules and optimizer helpers.

Kept in a separate file so it can be imported by both training and benchmarks
without pulling in the full train loop.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer


def build_adamw(
    params: Iterable[torch.nn.Parameter],
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
) -> Optimizer:
    """Standard GPT-class AdamW."""
    return AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)


def cosine_with_warmup(
    step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.1, min_lr_frac: float = 0.1
) -> float:
    """Cosine decay from base_lr to min_lr_frac*base_lr, with linear warmup."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if not 0.0 <= warmup_frac < 1.0:
        raise ValueError(f"warmup_frac must be in [0, 1), got {warmup_frac}")
    warmup_steps = max(int(total_steps * warmup_frac), 1)
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * min_lr_frac
    return min_lr + (base_lr - min_lr) * cos


def apply_lr(optimizer: Optimizer, lr: float) -> None:
    """Set all param-group learning rates to `lr`. In-place on the optimizer state only."""
    for group in optimizer.param_groups:
        group["lr"] = lr
