"""Unified `mosaic` CLI.

Commands:
    mosaic train --preset nano --iters 2000
    mosaic generate --ckpt checkpoints/best.pt --prompt "the sky"
    mosaic benchmark dense-vs-moe --preset nano --iters 1500
    mosaic benchmark specialization --ckpt checkpoints/best.pt
    mosaic info --preset nano
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from benchmarks.dense_vs_moe import run_benchmark as run_dense_vs_moe
from benchmarks.expert_specialization import run_specialization
from data.corpus import BPETokenizer
from mosaic import MOSAIC_NANO, MOSAIC_SMALL, MoEConfig, MoEModel
from training.generate import generate as sample_from_model
from training.train_cli import main as train_main

_PRESETS: dict[str, MoEConfig] = {"nano": MOSAIC_NANO, "small": MOSAIC_SMALL}


# ---- subcommand: generate --------------------------------------------------


def _cmd_generate(args: argparse.Namespace) -> int:
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = MoEConfig(**ck["config"])
    model = MoEModel(cfg)
    model.load_state_dict(ck["model_state"])
    tok = BPETokenizer().load_state_dict(ck["tokenizer"])

    ids = tok.encode(args.prompt) if args.prompt else [0]
    idx = torch.tensor([ids], dtype=torch.long)
    out = sample_from_model(
        model, idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if 0.0 < args.top_p < 1.0 else None,
    )
    text = tok.decode(out[0].tolist())
    print(text)
    return 0


# ---- subcommand: info ------------------------------------------------------


def _cmd_info(args: argparse.Namespace) -> int:
    cfg = _PRESETS[args.preset]
    model = MoEModel(cfg)
    params = model.num_parameters()
    print(f"preset:       {args.preset}")
    for k, v in asdict(cfg).items():
        print(f"  {k:<20} {v}")
    print(f"total params: {params:,}")
    return 0


# ---- subcommand: benchmark -------------------------------------------------


def _cmd_bench_dense(args: argparse.Namespace) -> int:
    run_dense_vs_moe(args.preset, args.iters, args.batch_size, Path(args.out_dir))
    print(f"[mosaic] wrote {args.out_dir}/dense_vs_moe.md")
    return 0


def _cmd_bench_spec(args: argparse.Namespace) -> int:
    run_specialization(Path(args.ckpt), args.samples_per_domain, Path(args.out_dir))
    print(f"[mosaic] wrote {args.out_dir}/specialization.md")
    return 0


# ---- parser ----------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mosaic", description="MOSAIC: MoE from scratch")
    sub = p.add_subparsers(dest="cmd", required=True)

    # train (delegates to training.train_cli)
    sub.add_parser("train", help="train a model (use --help for flags)")

    # generate
    g = sub.add_parser("generate", help="sample text from a trained checkpoint")
    g.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    g.add_argument("--prompt", type=str, default="the sky")
    g.add_argument("--max-new-tokens", type=int, default=80)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=0, help="0 disables top-k")
    g.add_argument("--top-p", type=float, default=0.0, help="0 disables top-p")
    g.set_defaults(fn=_cmd_generate)

    # info
    i = sub.add_parser("info", help="print a preset's config + param count")
    i.add_argument("--preset", choices=sorted(_PRESETS.keys()), default="nano")
    i.set_defaults(fn=_cmd_info)

    # benchmark
    b = sub.add_parser("benchmark", help="run a benchmark")
    b_sub = b.add_subparsers(dest="bench", required=True)

    bd = b_sub.add_parser("dense-vs-moe")
    bd.add_argument("--preset", choices=sorted(_PRESETS.keys()), default="nano")
    bd.add_argument("--iters", type=int, default=1500)
    bd.add_argument("--batch-size", type=int, default=16)
    bd.add_argument("--out-dir", type=str, default="benchmarks")
    bd.set_defaults(fn=_cmd_bench_dense)

    bs = b_sub.add_parser("specialization")
    bs.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    bs.add_argument("--samples-per-domain", type=int, default=40)
    bs.add_argument("--out-dir", type=str, default="benchmarks")
    bs.set_defaults(fn=_cmd_bench_spec)

    return p


def main() -> int:
    import sys
    # Special-case `mosaic train` so we reuse training.train_cli's own parser.
    if len(sys.argv) >= 2 and sys.argv[1] == "train":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        return int(train_main() or 0)

    parser = _build_parser()
    args = parser.parse_args()
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
