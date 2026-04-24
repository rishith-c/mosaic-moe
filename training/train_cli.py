"""CLI entry point for MOSAIC training.

Examples:
    python -m training.train_cli --preset nano --iters 2000
    python -m training.train_cli --preset small --iters 3000 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from data.corpus import BPETokenizer, generate_corpus
from mosaic import MOSAIC_NANO, MOSAIC_SMALL, MoEConfig
from training.train import TrainConfig, train_moe

_PRESETS: dict[str, MoEConfig] = {
    "nano": MOSAIC_NANO,
    "small": MOSAIC_SMALL,
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a MOSAIC MoE model.")
    p.add_argument(
        "--preset", choices=sorted(_PRESETS.keys()), default="nano", help="model preset"
    )
    p.add_argument("--iters", type=int, default=2000, help="number of training steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-interval", type=int, default=100)
    p.add_argument("--val-iters", type=int, default=20)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--corpus-samples", type=int, default=2000)
    p.add_argument("--vocab-size", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="checkpoints")
    p.add_argument("--device", type=str, default="auto",
                   help="auto | cpu | cuda | mps")
    return p


def main() -> int:
    args = _build_parser().parse_args()

    print(f"[mosaic] preset={args.preset} iters={args.iters} device={args.device}")
    text = generate_corpus(n_samples=args.corpus_samples, seed=args.seed)
    print(f"[mosaic] corpus: {len(text):,} chars")

    tokenizer = BPETokenizer().train(text, vocab_size=args.vocab_size)
    print(f"[mosaic] tokenizer vocab_size={tokenizer.vocab_size}")

    base_cfg = _PRESETS[args.preset]
    cfg = replace(base_cfg, vocab_size=tokenizer.vocab_size)
    print(f"[mosaic] model: d_model={cfg.d_model} n_layer={cfg.n_layer} "
          f"n_experts={cfg.n_experts} top_k={cfg.top_k}")

    tcfg = TrainConfig(
        iters=args.iters,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        grad_clip=args.grad_clip,
        val_interval=args.val_interval,
        val_iters=args.val_iters,
        log_interval=args.log_interval,
        seed=args.seed,
        out_dir=args.out_dir,
        device=args.device,
    )

    result = train_moe(cfg, tokenizer, text, tcfg)
    print(f"[mosaic] DONE. best_val_ce={result.best_val_ce:.4f} "
          f"final_train_ce={result.final_train_ce:.4f}")
    print(f"[mosaic] history: {result.history_path}")
    if result.ckpt_path is not None:
        print(f"[mosaic] checkpoint: {result.ckpt_path}")

    # Emit a small summary next to the history for the UI.
    summary = {
        "preset": args.preset,
        "best_val_ce": result.best_val_ce,
        "final_train_ce": result.final_train_ce,
        "iters": args.iters,
        "vocab_size": tokenizer.vocab_size,
    }
    Path(tcfg.out_dir, "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
