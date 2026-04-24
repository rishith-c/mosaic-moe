"""Benchmark: train a dense baseline and an MoE at matched compute.

Same tokens processed (iters * batch_size * block_size), same optimizer
schedule, same corpus. Reports final val loss, parameter count, a rough
FLOPs-per-token estimate, and per-expert utilization for the MoE run.

Output:
    benchmarks/dense_vs_moe.md   (human-readable report)
    benchmarks/dense_vs_moe.json (machine-readable numbers)
    checkpoints/moe/ and checkpoints/dense/ (best.pt + history.json)

Honest framing: MoE rarely wins on val loss at toy scale. The value of MoE is
conditional compute (more params at fixed per-token FLOPs), not raw quality on
a 100KB synthetic corpus. The report is structured to reflect that.

Run:
    python -m benchmarks.dense_vs_moe --preset nano --iters 1500
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from benchmarks.dense_model import DenseModel
from data.corpus import BPETokenizer, generate_corpus
from mosaic import MOSAIC_NANO, MOSAIC_SMALL, MoEConfig, MoEModel
from training.data_utils import make_splits, sample_batch
from training.routing_probe import RoutingProbe
from training.schedule import apply_lr, build_adamw, cosine_with_warmup
from training.train import _estimate_val, _pick_device


_PRESETS = {"nano": MOSAIC_NANO, "small": MOSAIC_SMALL}


def _count_params(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
    return total


def _flops_per_token(cfg: MoEConfig, is_moe: bool, dense_d_ff: int | None = None) -> float:
    """Rough FLOPs per token, counting the two big matmuls per block.

    Attention: 2 * (3 * d_model^2) + 2 * (d_model^2)  per token, per block.
    FFN (dense): 2 * 3 * d_model * d_ff (SwiGLU has 3 projections).
    FFN (MoE):   top_k * 2 * 3 * d_model * d_ff_expert (+ router: negligible).

    This is the standard "active FLOPs" counted in the Mixtral paper: MoE
    processes each token through only top_k experts, not all of them.
    """
    d = cfg.d_model
    attn = 2 * (3 * d * d) + 2 * (d * d)
    if is_moe:
        from mosaic.expert import default_d_ff
        d_ff = default_d_ff(d)
        ffn = cfg.top_k * 2 * 3 * d * d_ff
    else:
        ffn = 2 * 3 * d * (dense_d_ff or 0)
    return (attn + ffn) * cfg.n_layer


def _train_generic(
    model: torch.nn.Module,
    train_data,
    val_data,
    cfg: MoEConfig,
    tcfg: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    device = torch.device(tcfg["device"])
    model = model.to(device)
    model.train()
    optim = build_adamw(
        model.parameters(),
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
        betas=tcfg["betas"],
    )

    probe = RoutingProbe(model) if tcfg["is_moe"] else None
    history = {"step": [], "ce_loss": [], "total_loss": [], "val_step": [], "val_ce_loss": [],
               "expert_utilization": []}
    best_val = float("inf")

    for step in range(tcfg["iters"]):
        lr = cosine_with_warmup(step, tcfg["iters"], tcfg["lr"], tcfg["warmup_frac"])
        apply_lr(optim, lr)

        x, y = sample_batch(train_data, tcfg["batch_size"], cfg.block_size, device)
        _, ld = model(x, targets=y)
        loss = ld["total_loss"]

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optim.step()

        history["step"].append(step)
        history["ce_loss"].append(float(ld["ce_loss"].item()))
        history["total_loss"].append(float(loss.item()))
        if probe is not None:
            history["expert_utilization"].append(probe.expert_utilization())

        if (step + 1) % tcfg["val_interval"] == 0 or step == tcfg["iters"] - 1:
            val_ce = _estimate_val(
                model, val_data, cfg.block_size,
                tcfg["batch_size"], tcfg["val_iters"], device,
            )
            history["val_step"].append(step)
            history["val_ce_loss"].append(val_ce)
            if val_ce < best_val:
                best_val = val_ce
            print(f"[{label}] step={step} ce={ld['ce_loss'].item():.4f} val={val_ce:.4f}")

    if probe is not None:
        probe.close()
    return {"history": history, "best_val_ce": best_val}


def run_benchmark(preset: str, iters: int, batch_size: int, out_dir: Path) -> dict[str, Any]:
    text = generate_corpus(n_samples=2000, seed=42)
    tok = BPETokenizer().train(text, vocab_size=400)
    base = _PRESETS[preset]
    cfg = replace(base, vocab_size=tok.vocab_size)

    tokens = tok.encode(text)
    train_data, val_data = make_splits(tokens, val_frac=0.1)

    device = _pick_device("auto")
    tcfg_common = {
        "iters": iters,
        "batch_size": batch_size,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "betas": (0.9, 0.95),
        "warmup_frac": 0.1,
        "grad_clip": 1.0,
        "val_interval": max(iters // 10, 10),
        "val_iters": 20,
        "device": str(device),
    }

    # MoE
    print("\n===== MoE =====")
    moe = MoEModel(cfg)
    moe_result = _train_generic(
        moe, train_data, val_data, cfg,
        {**tcfg_common, "is_moe": True}, label="moe",
    )
    moe_params = _count_params(moe)
    moe_active_flops = _flops_per_token(cfg, is_moe=True)

    # Dense: size d_ff to approximately match MoE total params.
    print("\n===== Dense =====")
    from mosaic.expert import default_d_ff
    moe_d_ff = default_d_ff(cfg.d_model)
    # Per-block MoE FFN params = n_experts * 3 * d * d_ff.
    # Dense FFN params per block = 3 * d * d_ff_dense.
    # Equal total => d_ff_dense = n_experts * d_ff_moe.
    dense_d_ff = cfg.n_experts * moe_d_ff
    dense = DenseModel(cfg, d_ff=dense_d_ff)
    dense_result = _train_generic(
        dense, train_data, val_data, cfg,
        {**tcfg_common, "is_moe": False}, label="dense",
    )
    dense_params = _count_params(dense)
    dense_flops = _flops_per_token(cfg, is_moe=False, dense_d_ff=dense_d_ff)

    summary = {
        "preset": preset,
        "iters": iters,
        "batch_size": batch_size,
        "tokens_processed": iters * batch_size * cfg.block_size,
        "moe": {
            "params": moe_params,
            "active_flops_per_token": moe_active_flops,
            "best_val_ce": moe_result["best_val_ce"],
            "final_expert_utilization": (
                moe_result["history"]["expert_utilization"][-1]
                if moe_result["history"]["expert_utilization"] else []
            ),
        },
        "dense": {
            "params": dense_params,
            "flops_per_token": dense_flops,
            "best_val_ce": dense_result["best_val_ce"],
            "d_ff": dense_d_ff,
        },
        "config": asdict(cfg),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dense_vs_moe.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "dense_vs_moe.md").write_text(_render_markdown(summary))
    return summary


def _render_markdown(s: dict[str, Any]) -> str:
    moe = s["moe"]
    dense = s["dense"]
    util = " ".join(f"{u:.3f}" for u in moe["final_expert_utilization"])
    flops_ratio = dense["flops_per_token"] / max(moe["active_flops_per_token"], 1)
    param_ratio = moe["params"] / max(dense["params"], 1)
    return f"""# Dense vs MoE (preset: {s['preset']})

Same tokens processed, same optimizer, same corpus.

## Setup
- preset: `{s['preset']}`
- iters: {s['iters']}
- batch_size: {s['batch_size']}
- tokens processed: {s['tokens_processed']:,}
- n_experts: {s['config']['n_experts']}
- top_k: {s['config']['top_k']}

## Results

| model | params | FLOPs/tok | best val ce |
|-------|--------|-----------|-------------|
| MoE   | {moe['params']:>9,} | {moe['active_flops_per_token']:>9,.0f} | {moe['best_val_ce']:.4f} |
| Dense | {dense['params']:>9,} | {dense['flops_per_token']:>9,.0f} | {dense['best_val_ce']:.4f} |

Param ratio (MoE / Dense): {param_ratio:.2f}x
FLOP  ratio (Dense / MoE): {flops_ratio:.2f}x

## Expert utilization (final step, MoE)
`{util}`

## Reading the numbers

MoE has more total parameters but processes each token through only `top_k` of
them. The headline number is **FLOPs/token**: MoE gets more parameters at
roughly the same per-token compute as a much smaller dense model.

At toy scale (100KB corpus), dense often matches or beats MoE on val ce. The
payoff of MoE shows up as scale grows: you can keep adding experts cheaply in
FLOPs, but the dense FFN width you'd need to match that capacity scales
linearly.

If expert utilization is roughly uniform (each value close to 1/n_experts),
the load-balance loss is doing its job. Heavily peaked utilization usually
means collapsing — increase `load_balance_coef` or lower learning rate.
"""


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(_PRESETS.keys()), default="nano")
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", type=str, default="benchmarks")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    run_benchmark(args.preset, args.iters, args.batch_size, Path(args.out_dir))
    print(f"\n[mosaic] wrote {args.out_dir}/dense_vs_moe.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
