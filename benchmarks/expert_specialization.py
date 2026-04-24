"""Do experts specialize by domain?

After training, for each domain (weather/cooking/animals/colors/numbers/places)
collect router probability distributions on held-out sentences. Plot an
N_domains x N_experts heatmap. If training + load-balance is healthy, we
expect different experts to fire for different domains.

Output:
    benchmarks/specialization.md
    benchmarks/specialization_heatmap.png
    benchmarks/specialization.json

Run:
    python -m benchmarks.expert_specialization --ckpt checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.corpus import DOMAINS, BPETokenizer, generate_domain_samples
from mosaic import MoEConfig, MoEModel
from training.routing_probe import RoutingProbe


def _load_checkpoint(ckpt_path: Path) -> tuple[MoEModel, BPETokenizer, MoEConfig]:
    """Reconstruct a trained MoEModel + its tokenizer from a saved checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ck["config"]
    cfg = MoEConfig(**cfg_dict)
    model = MoEModel(cfg)
    model.load_state_dict(ck["model_state"])
    tok = BPETokenizer()
    tok.load_state_dict(ck["tokenizer"])
    return model, tok, cfg


@torch.no_grad()
def _routing_for_sentences(
    model: MoEModel, tokenizer: BPETokenizer, sentences: list[str], device: torch.device
) -> np.ndarray:
    """Average per-expert probability across ALL tokens in `sentences`.

    Returns a 1D numpy array of shape (n_experts,).
    """
    model.eval()
    probe = RoutingProbe(model)
    try:
        accum = np.zeros(model.config.n_experts, dtype=np.float64)
        total_tokens = 0
        for text in sentences:
            ids = tokenizer.encode(text)
            if not ids:
                continue
            ids = ids[: model.config.block_size]
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            model(x)
            # Average across layers and tokens.
            for layer in probe.layers:
                if layer.probs_full is None:
                    continue
                p = layer.probs_full.detach().cpu().numpy()
                accum += p.sum(axis=0)
                total_tokens += p.shape[0]
        if total_tokens == 0:
            return np.zeros(model.config.n_experts)
        return accum / total_tokens
    finally:
        probe.close()


def run_specialization(
    ckpt_path: Path, samples_per_domain: int, out_dir: Path
) -> dict[str, Any]:
    model, tokenizer, cfg = _load_checkpoint(ckpt_path)
    device = torch.device("cpu")  # small eval; cpu is fine
    model.to(device)

    heatmap = np.zeros((len(DOMAINS), cfg.n_experts), dtype=np.float64)
    for i, domain in enumerate(DOMAINS):
        sentences = generate_domain_samples(domain, samples_per_domain, seed=9999 + i)
        heatmap[i] = _routing_for_sentences(model, tokenizer, sentences, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "specialization_heatmap.png"
    _plot_heatmap(heatmap, list(DOMAINS), cfg.n_experts, png_path)

    # Specialization score: normalized entropy (lower = more specialized).
    uniform_entropy = np.log(cfg.n_experts)
    entropies = []
    for row in heatmap:
        p = row / max(row.sum(), 1e-12)
        p = np.clip(p, 1e-12, 1.0)
        entropies.append(float((-p * np.log(p)).sum()))
    avg_entropy = float(np.mean(entropies))
    specialization = 1.0 - (avg_entropy / uniform_entropy)

    summary = {
        "domains": list(DOMAINS),
        "n_experts": cfg.n_experts,
        "heatmap": heatmap.tolist(),
        "per_domain_entropy": entropies,
        "avg_entropy": avg_entropy,
        "uniform_entropy": float(uniform_entropy),
        "specialization_score": specialization,
        "heatmap_png": str(png_path),
    }
    (out_dir / "specialization.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "specialization.md").write_text(_render_markdown(summary))
    return summary


def _plot_heatmap(
    heatmap: np.ndarray, domains: list[str], n_experts: int, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(max(n_experts * 0.9, 5), len(domains) * 0.7 + 1))
    im = ax.imshow(heatmap, aspect="auto", cmap="viridis")
    ax.set_xticks(range(n_experts))
    ax.set_xticklabels([f"E{i}" for i in range(n_experts)])
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels(domains)
    ax.set_xlabel("expert")
    ax.set_ylabel("domain")
    ax.set_title("Router probability by domain")
    fig.colorbar(im, ax=ax, label="mean P(expert | domain)")
    for i in range(len(domains)):
        for j in range(n_experts):
            ax.text(j, i, f"{heatmap[i, j]:.2f}", ha="center", va="center",
                    color="white" if heatmap[i, j] < 0.4 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _render_markdown(s: dict[str, Any]) -> str:
    rows = []
    header = "| domain | " + " | ".join(f"E{i}" for i in range(s["n_experts"])) + " |"
    sep = "|--------|" + "|".join(["-----"] * s["n_experts"]) + "|"
    rows.append(header)
    rows.append(sep)
    for domain, row in zip(s["domains"], s["heatmap"]):
        cells = " | ".join(f"{v:.3f}" for v in row)
        rows.append(f"| {domain} | {cells} |")

    spec = s["specialization_score"]
    interp = (
        "experts are clearly specialized by domain"
        if spec > 0.3
        else "routing is close to uniform; little specialization"
        if spec < 0.1
        else "mild specialization"
    )

    return f"""# Expert specialization

For each domain we feed held-out sentences through the trained model and
average the router softmax across all tokens in all layers.

![heatmap](specialization_heatmap.png)

## Per-domain routing probability

{chr(10).join(rows)}

## Specialization score

Normalized entropy gap vs uniform: **{spec:.3f}** ({interp}).

- Uniform entropy (log {s['n_experts']}): {s['uniform_entropy']:.3f}
- Average per-domain entropy: {s['avg_entropy']:.3f}

Score = 1 - avg_entropy / uniform_entropy. 0 = no specialization, 1 = perfect
specialization (each domain routes to exactly one expert).

## What this means

If you see different experts firing for different domains, the model learned
a domain structure without being told about it. The load-balance loss pushed
experts away from each other; the token stream provided the signal that
determines *which* expert covers *which* domain.
"""


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    p.add_argument("--samples-per-domain", type=int, default=40)
    p.add_argument("--out-dir", type=str, default="benchmarks")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    run_specialization(ckpt, args.samples_per_domain, Path(args.out_dir))
    print(f"[mosaic] wrote {args.out_dir}/specialization.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
