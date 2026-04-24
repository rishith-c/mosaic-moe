"""MOSAIC data: synthetic multi-domain corpus + byte-BPE tokenizer."""

from __future__ import annotations

from data.corpus import BPETokenizer, DOMAINS, generate_corpus, generate_domain_samples

__all__ = ["BPETokenizer", "DOMAINS", "generate_corpus", "generate_domain_samples"]
