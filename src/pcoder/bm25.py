"""BM25 ranking over small collections of text, with code-aware tokenizing.

Used to search the archived conversation and to find code by describing it. No model or
embedding is needed, so it is instant and uses almost no memory.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[A-Za-z0-9]+")
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")
STOP_WORDS = frozenset({"the", "a", "an", "of", "to", "in", "is", "and", "or", "for", "on", "it"})


def tokenize(text: str) -> list[str]:
    """Lowercase words; snake_case and camelCase identifiers are split into their parts."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        parts = _CAMEL.sub(r"\1 \2", word).lower().split()
        tokens += [p for p in parts if p not in STOP_WORDS]
        if len(parts) > 1:
            tokens.append(word.lower())  # the whole identifier also matches exactly
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        self._tfs = [Counter(tokenize(d)) for d in documents]
        self._lengths = [sum(tf.values()) for tf in self._tfs]
        self._avg = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(documents)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def top(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """The k best (document index, score) pairs with a positive score, best first."""
        terms = tokenize(query)
        scored: list[tuple[int, float]] = []
        for i, tf in enumerate(self._tfs):
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + self._k1 * (1 - self._b + self._b * self._lengths[i] / (self._avg or 1))
                score += self._idf.get(term, 0.0) * f * (self._k1 + 1) / denom
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]
