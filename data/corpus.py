"""Synthetic multi-domain corpus + byte-BPE tokenizer for MOSAIC.

The corpus is deliberately simple: template-generated sentences across six
semantic domains (weather, cooking, animals, colors, numbers, places). This
gives the MoE enough recurring patterns per domain that expert specialization
can emerge under the load-balance pressure.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

# ----- Domain templates -----------------------------------------------------

DOMAINS: Tuple[str, ...] = (
    "weather",
    "cooking",
    "animals",
    "colors",
    "numbers",
    "places",
)

_WEATHER = {
    "subjects": ["the sky", "the morning", "the evening", "the afternoon", "the coast"],
    "verbs": ["feels", "looks", "turns", "becomes", "grows"],
    "adjectives": ["cloudy", "sunny", "rainy", "windy", "foggy", "crisp", "humid", "stormy"],
    "extras": [
        "before the storm arrives",
        "as the breeze picks up",
        "when the clouds drift in",
        "after a long night",
        "while the sun rises slowly",
    ],
}

_COOKING = {
    "subjects": ["the chef", "the baker", "the cook", "my grandmother", "the apprentice"],
    "verbs": ["simmers", "roasts", "whisks", "chops", "seasons", "kneads", "stirs"],
    "objects": ["the broth", "the dough", "the onions", "the garlic", "the tomatoes", "the butter"],
    "extras": [
        "until it turns golden",
        "with a pinch of salt",
        "on low heat",
        "for about ten minutes",
        "until fragrant",
    ],
}

_ANIMALS = {
    "subjects": ["the fox", "a wolf", "the rabbit", "an owl", "the deer", "a small bear"],
    "verbs": ["runs", "jumps", "sleeps", "hunts", "watches", "listens"],
    "locations": ["through the forest", "near the river", "under the oak tree", "across the meadow"],
    "extras": [
        "at dawn",
        "in complete silence",
        "while the others rest",
        "with careful steps",
        "when the stars appear",
    ],
}

_COLORS = {
    "subjects": ["the painter", "the artist", "the designer", "the child"],
    "verbs": ["mixes", "prefers", "chooses", "layers", "blends"],
    "colors": ["crimson", "turquoise", "violet", "amber", "ivory", "cobalt", "ochre", "emerald"],
    "extras": [
        "against a pale background",
        "with a steady hand",
        "across the canvas",
        "in soft evening light",
        "as the paint dries",
    ],
}

_NUMBERS = {
    "subjects": ["the analyst", "the student", "the teacher", "the accountant"],
    "verbs": ["counts", "adds", "multiplies", "subtracts", "divides"],
    "nouns": [
        "seventeen apples",
        "forty two papers",
        "eight measurements",
        "a dozen receipts",
        "three hundred grains",
    ],
    "extras": [
        "before the deadline",
        "without making a mistake",
        "twice for good measure",
        "on a small notepad",
        "while humming quietly",
    ],
}

_PLACES = {
    "subjects": ["the traveler", "the explorer", "the visitor", "the pilgrim"],
    "verbs": ["arrives at", "departs from", "walks through", "photographs", "describes"],
    "locations": [
        "the old harbor",
        "the marketplace",
        "a quiet monastery",
        "the glass bridge",
        "a crowded station",
    ],
    "extras": [
        "just before sunset",
        "in a foreign language",
        "with a worn backpack",
        "and writes in a journal",
        "on the first day of spring",
    ],
}


def _gen_weather(rng: random.Random) -> str:
    return (
        f"{rng.choice(_WEATHER['subjects'])} {rng.choice(_WEATHER['verbs'])} "
        f"{rng.choice(_WEATHER['adjectives'])} {rng.choice(_WEATHER['extras'])}."
    )


def _gen_cooking(rng: random.Random) -> str:
    return (
        f"{rng.choice(_COOKING['subjects'])} {rng.choice(_COOKING['verbs'])} "
        f"{rng.choice(_COOKING['objects'])} {rng.choice(_COOKING['extras'])}."
    )


def _gen_animals(rng: random.Random) -> str:
    return (
        f"{rng.choice(_ANIMALS['subjects'])} {rng.choice(_ANIMALS['verbs'])} "
        f"{rng.choice(_ANIMALS['locations'])} {rng.choice(_ANIMALS['extras'])}."
    )


def _gen_colors(rng: random.Random) -> str:
    return (
        f"{rng.choice(_COLORS['subjects'])} {rng.choice(_COLORS['verbs'])} "
        f"{rng.choice(_COLORS['colors'])} and {rng.choice(_COLORS['colors'])} "
        f"{rng.choice(_COLORS['extras'])}."
    )


def _gen_numbers(rng: random.Random) -> str:
    return (
        f"{rng.choice(_NUMBERS['subjects'])} {rng.choice(_NUMBERS['verbs'])} "
        f"{rng.choice(_NUMBERS['nouns'])} {rng.choice(_NUMBERS['extras'])}."
    )


def _gen_places(rng: random.Random) -> str:
    return (
        f"{rng.choice(_PLACES['subjects'])} {rng.choice(_PLACES['verbs'])} "
        f"{rng.choice(_PLACES['locations'])} {rng.choice(_PLACES['extras'])}."
    )


_GENERATORS = {
    "weather": _gen_weather,
    "cooking": _gen_cooking,
    "animals": _gen_animals,
    "colors": _gen_colors,
    "numbers": _gen_numbers,
    "places": _gen_places,
}


def generate_domain_samples(
    domain: str, n: int, seed: int = 42
) -> List[str]:
    """Generate n sentences from a single domain. Deterministic for a given seed."""
    if domain not in _GENERATORS:
        raise ValueError(f"unknown domain {domain!r}; must be one of {DOMAINS}")
    rng = random.Random(hash((domain, seed)) & 0xFFFFFFFF)
    return [_GENERATORS[domain](rng) for _ in range(n)]


def generate_corpus(n_samples: int = 2000, seed: int = 42) -> str:
    """Generate a multi-domain synthetic corpus.

    Returns a newline-separated string. n_samples is the total sentence count,
    split evenly across domains. With the default the output is ~100 KB.
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    per_domain = n_samples // len(DOMAINS)
    leftover = n_samples - per_domain * len(DOMAINS)

    rng = random.Random(seed)
    sentences: List[str] = []
    for i, domain in enumerate(DOMAINS):
        count = per_domain + (1 if i < leftover else 0)
        sentences.extend(generate_domain_samples(domain, count, seed=seed + i))
    rng.shuffle(sentences)
    return "\n".join(sentences) + "\n"


# ----- Byte-BPE tokenizer ---------------------------------------------------


@dataclass
class _MergeRule:
    pair: Tuple[int, int]
    new_id: int


class BPETokenizer:
    """Minimal byte-level BPE.

    Trained with `train(text, vocab_size)`. Byte IDs 0..255 are reserved for
    the raw byte alphabet; merges extend IDs from 256 upward.
    """

    def __init__(self) -> None:
        self.merges: List[_MergeRule] = []
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ---- training ----

    def train(self, text: str, vocab_size: int = 400) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte-level BPE")
        ids: List[int] = list(text.encode("utf-8"))
        num_merges = vocab_size - 256
        for i in range(num_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            best_pair, best_count = pairs.most_common(1)[0]
            if best_count < 2:
                break
            new_id = 256 + i
            ids = _merge(ids, best_pair, new_id)
            self.merges.append(_MergeRule(pair=best_pair, new_id=new_id))
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
        return self

    # ---- encode/decode ----

    def encode(self, text: str) -> List[int]:
        ids: List[int] = list(text.encode("utf-8"))
        for rule in self.merges:
            ids = _merge(ids, rule.pair, rule.new_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---- serialization ----

    def state_dict(self) -> Dict[str, List[int]]:
        return {
            "merges": [list(r.pair) + [r.new_id] for r in self.merges],
        }

    def load_state_dict(self, state: Dict[str, List[List[int]]]) -> "BPETokenizer":
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        for triple in state["merges"]:
            a, b, new_id = triple
            self.merges.append(_MergeRule(pair=(a, b), new_id=new_id))
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        return self


def _merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Return a NEW list with all occurrences of pair replaced by new_id."""
    out: List[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
