"""MOSAIC training loop.

Usage:
    from mosaic import MOSAIC_NANO, MoEModel
    from dataclasses import replace
    from data import BPETokenizer, generate_corpus
    from training import train_moe, TrainConfig

    text = generate_corpus()
    tok = BPETokenizer().train(text, vocab_size=400)
    cfg = replace(MOSAIC_NANO, vocab_size=tok.vocab_size)
    result = train_moe(cfg, tok, text, TrainConfig(iters=1000))

Writes best-by-val-ce checkpoint and history.json under TrainConfig.out_dir.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from torch import Tensor

from mosaic import MoEConfig, MoEModel
from training.data_utils import make_splits, sample_batch
from training.routing_probe import RoutingProbe
from training.schedule import apply_lr, build_adamw, cosine_with_warmup


@dataclass
class TrainConfig:
    """Hyperparameters for the train loop (not the model)."""

    iters: int = 2000
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    val_interval: int = 100
    val_iters: int = 20
    log_interval: int = 25
    val_frac: float = 0.1
    seed: int = 42
    out_dir: str = "checkpoints"
    device: str = "auto"


@dataclass
class TrainResult:
    best_val_ce: float
    final_train_ce: float
    history_path: Path
    ckpt_path: Optional[Path]


# --- helpers ---------------------------------------------------------------


def _pick_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _estimate_val(
    model: torch.nn.Module,
    val_data: Tensor,
    block_size: int,
    batch_size: int,
    iters: int,
    device: torch.device,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(iters):
        x, y = sample_batch(val_data, batch_size, block_size, device)
        _, ld = model(x, targets=y)
        losses.append(float(ld["ce_loss"].item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def _save_checkpoint(
    path: Path, model: torch.nn.Module, cfg: MoEConfig, tokenizer_state: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(cfg),
            "tokenizer": tokenizer_state,
        },
        path,
    )


# --- main loop -------------------------------------------------------------


def train_moe(
    cfg: MoEConfig,
    tokenizer: Any,
    text: str,
    train_cfg: Optional[TrainConfig] = None,
    on_step: Optional[Callable[[dict], None]] = None,
) -> TrainResult:
    """Train an MoE model on `text` using `tokenizer`. Returns a TrainResult.

    Args:
        cfg: model configuration (vocab_size should match tokenizer.vocab_size).
        tokenizer: anything with .encode(text) -> list[int] and .state_dict().
        text: raw training text (split internally into train/val).
        train_cfg: training hyperparameters. Uses defaults if omitted.
        on_step: optional callback invoked once per training step with a dict of
            scalars + expert_utilization (list[float]).
    """
    tcfg = train_cfg or TrainConfig()
    torch.manual_seed(tcfg.seed)
    device = _pick_device(tcfg.device)

    tokens = tokenizer.encode(text)
    train_data, val_data = make_splits(tokens, tcfg.val_frac)

    model = MoEModel(cfg).to(device)
    model.train()
    probe = RoutingProbe(model)
    optim = build_adamw(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, betas=tcfg.betas
    )

    out_dir = Path(tcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    history_path = out_dir / "history.json"

    history: dict[str, list] = {
        "step": [],
        "ce_loss": [],
        "load_balance": [],
        "z_loss": [],
        "total_loss": [],
        "lr": [],
        "expert_utilization": [],
        "val_step": [],
        "val_ce_loss": [],
        "config": asdict(cfg),
        "train_config": asdict(tcfg),
    }

    best_val = float("inf")
    last_train_ce = float("inf")
    start = time.time()

    try:
        for step in range(tcfg.iters):
            lr = cosine_with_warmup(step, tcfg.iters, tcfg.lr, tcfg.warmup_frac)
            apply_lr(optim, lr)

            x, y = sample_batch(train_data, tcfg.batch_size, cfg.block_size, device)
            logits, ld = model(x, targets=y)
            loss = ld["total_loss"]

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            optim.step()

            util = probe.expert_utilization()
            ce_val = float(ld["ce_loss"].item())
            lb_val = float(ld["load_balance"].item())
            zl_val = float(ld["z_loss"].item())
            tot_val = float(loss.item())

            history["step"].append(step)
            history["ce_loss"].append(ce_val)
            history["load_balance"].append(lb_val)
            history["z_loss"].append(zl_val)
            history["total_loss"].append(tot_val)
            history["lr"].append(float(lr))
            history["expert_utilization"].append(util)
            last_train_ce = ce_val

            if on_step is not None:
                on_step(
                    {
                        "step": step,
                        "ce_loss": ce_val,
                        "load_balance": lb_val,
                        "z_loss": zl_val,
                        "total_loss": tot_val,
                        "lr": lr,
                        "expert_utilization": util,
                    }
                )

            if step % tcfg.log_interval == 0 or step == tcfg.iters - 1:
                elapsed = time.time() - start
                print(
                    f"[{step:5d}/{tcfg.iters}] ce={ce_val:.4f} "
                    f"lb={lb_val:.4f} zl={zl_val:.4f} lr={lr:.2e} t={elapsed:.1f}s"
                )

            do_val = (step + 1) % tcfg.val_interval == 0 or step == tcfg.iters - 1
            if do_val:
                val_ce = _estimate_val(
                    model, val_data, cfg.block_size, tcfg.batch_size,
                    tcfg.val_iters, device,
                )
                history["val_step"].append(step)
                history["val_ce_loss"].append(val_ce)
                print(f"       val_ce={val_ce:.4f} (best={best_val:.4f})")
                if val_ce < best_val:
                    best_val = val_ce
                    tok_state = (
                        tokenizer.state_dict() if hasattr(tokenizer, "state_dict") else {}
                    )
                    _save_checkpoint(ckpt_path, model, cfg, tok_state)
                history_path.write_text(json.dumps(history, indent=2))
    finally:
        probe.close()

    history_path.write_text(json.dumps(history, indent=2))
    return TrainResult(
        best_val_ce=best_val,
        final_train_ce=last_train_ce,
        history_path=history_path,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )
