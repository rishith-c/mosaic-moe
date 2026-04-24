"""Tokenizer round-trip and size tests."""

from __future__ import annotations

from data.corpus import BPETokenizer, generate_corpus


def test_tokenizer_round_trip() -> None:
    text = generate_corpus(n_samples=200, seed=3)
    tok = BPETokenizer().train(text, vocab_size=400)
    sample = "the fox runs through the forest at dawn."
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    assert decoded == sample


def test_tokenizer_vocab_bounds() -> None:
    text = generate_corpus(n_samples=200, seed=3)
    tok = BPETokenizer().train(text, vocab_size=400)
    assert 256 <= tok.vocab_size <= 400


def test_tokenizer_state_dict_round_trip() -> None:
    text = generate_corpus(n_samples=100, seed=11)
    a = BPETokenizer().train(text, vocab_size=320)
    state = a.state_dict()
    b = BPETokenizer().load_state_dict(state)
    sample = "the artist mixes crimson and violet across the canvas."
    assert a.encode(sample) == b.encode(sample)
    assert a.decode(a.encode(sample)) == sample
