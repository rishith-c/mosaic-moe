"""One-shot demo: generate a corpus, train a tiny MoE, sample from it.

Run:
    python quickstart.py

This is the fastest way to see MOSAIC end-to-end. It uses the nano preset and
a very short training run (200 iters), so expect weak samples - the point is
to verify everything wires together. For a real run use:

    python -m training.train_cli --preset nano --iters 2000
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from data.corpus import BPETokenizer, generate_corpus
from mosaic import MOSAIC_NANO
from training import TrainConfig, train_moe
from training.generate import generate


def main() -> None:
    print("[mosaic] generating corpus...")
    text = generate_corpus(n_samples=1500, seed=42)

    print("[mosaic] training tokenizer (vocab=320)...")
    tok = BPETokenizer().train(text, vocab_size=320)

    print(f"[mosaic] tokenizer vocab_size={tok.vocab_size}")
    cfg = replace(MOSAIC_NANO, vocab_size=tok.vocab_size, block_size=64)

    print("[mosaic] training nano MoE for 200 iters...")
    tcfg = TrainConfig(
        iters=200,
        batch_size=16,
        val_interval=50,
        val_iters=5,
        log_interval=20,
        out_dir="checkpoints",
    )
    result = train_moe(cfg, tok, text, tcfg)
    print(f"[mosaic] best_val_ce={result.best_val_ce:.4f}")

    # Load best checkpoint and sample.
    if result.ckpt_path and Path(result.ckpt_path).exists():
        ck = torch.load(result.ckpt_path, map_location="cpu", weights_only=False)
        from mosaic import MoEConfig, MoEModel
        best_cfg = MoEConfig(**ck["config"])
        model = MoEModel(best_cfg)
        model.load_state_dict(ck["model_state"])
        tok2 = BPETokenizer().load_state_dict(ck["tokenizer"])
        ids = tok2.encode("the chef")
        idx = torch.tensor([ids], dtype=torch.long)
        out = generate(model, idx, max_new_tokens=40, temperature=0.8, top_k=40)
        print("\n[mosaic] sample:\n")
        print(tok2.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
