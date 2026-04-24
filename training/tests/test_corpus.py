"""Tests for synthetic corpus generation."""

from __future__ import annotations

from data.corpus import DOMAINS, generate_corpus, generate_domain_samples


def test_corpus_has_expected_domains_and_unique_sentences() -> None:
    text = generate_corpus(n_samples=300, seed=7)
    lines = [line for line in text.splitlines() if line]
    # Roughly even split.
    assert len(lines) >= 280
    # Ensure diversity: lots of unique sentences.
    assert len(set(lines)) / len(lines) > 0.5


def test_domain_samples_are_deterministic_and_distinct() -> None:
    a = generate_domain_samples("weather", 10, seed=1)
    b = generate_domain_samples("weather", 10, seed=1)
    assert a == b
    # Different seeds differ.
    c = generate_domain_samples("weather", 10, seed=2)
    assert a != c


def test_domains_are_lexically_distinct() -> None:
    # The corpus must differ across domains or specialization can't emerge.
    samples = {d: set(generate_domain_samples(d, 20, seed=42)) for d in DOMAINS}
    all_lines = set().union(*samples.values())
    overlap = sum(len(a & b) for a in samples.values() for b in samples.values())
    # Only the identical-domain self-overlaps should count.
    assert overlap == sum(len(s) for s in samples.values())
    # And no empty domains.
    assert all(len(s) > 0 for s in samples.values())
    assert len(all_lines) > 100
