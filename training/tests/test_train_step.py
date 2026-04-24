"""Smoke test: a handful of training steps on the nano preset must run cleanly
and produce a valid history.json with expert_utilization arrays."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from data.corpus import BPETokenizer, generate_corpus
from mosaic import MOSAIC_NANO
from training import TrainConfig, train_moe


def test_train_step_runs(tmp_path: Path) -> None:
    text = generate_corpus(n_samples=250, seed=5)
    tok = BPETokenizer().train(text, vocab_size=320)
    cfg = replace(MOSAIC_NANO, vocab_size=tok.vocab_size, block_size=64)
    tcfg = TrainConfig(
        iters=6,
        batch_size=4,
        val_interval=3,
        val_iters=2,
        log_interval=100,  # silent
        out_dir=str(tmp_path),
        device="cpu",
    )
    result = train_moe(cfg, tok, text, tcfg)
    assert result.history_path.exists()
    history = json.loads(result.history_path.read_text())

    assert len(history["step"]) == 6
    assert len(history["ce_loss"]) == 6
    assert len(history["load_balance"]) == 6
    assert len(history["z_loss"]) == 6
    assert len(history["total_loss"]) == 6
    assert len(history["expert_utilization"]) == 6

    # Every utilization row must be a length-n_experts list of floats in [0, 1].
    for row in history["expert_utilization"]:
        assert isinstance(row, list)
        assert len(row) == cfg.n_experts
        for v in row:
            assert isinstance(v, float)
            assert 0.0 <= v <= 1.0 + 1e-6

    # At least one validation point.
    assert len(history["val_step"]) >= 1
    assert len(history["val_ce_loss"]) == len(history["val_step"])


def test_history_json_contains_config(tmp_path: Path) -> None:
    text = generate_corpus(n_samples=250, seed=5)
    tok = BPETokenizer().train(text, vocab_size=320)
    cfg = replace(MOSAIC_NANO, vocab_size=tok.vocab_size, block_size=64)
    tcfg = TrainConfig(
        iters=4, batch_size=4, val_interval=2, val_iters=2,
        log_interval=100, out_dir=str(tmp_path), device="cpu",
    )
    result = train_moe(cfg, tok, text, tcfg)
    history = json.loads(result.history_path.read_text())
    assert history["config"]["n_experts"] == cfg.n_experts
    assert history["config"]["top_k"] == cfg.top_k
    assert history["train_config"]["iters"] == 4
