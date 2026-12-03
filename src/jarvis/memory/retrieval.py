"""Okapi BM25 ranking, implemented from scratch.

Used to recall the long-term memories most relevant to a query. BM25 scores a
document d for query q as

    score(d, q) = sum_{t in q} IDF(t) * f(t,d) * (k1 + 1)
                                   / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))

with IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_STOPWORDS = frozenset(
    (
        "a an and are as at be by did do does for from has have how i in is it its me my of on "
        "or our that the their this to was what when where which who why will with you your"
    ).split()
)


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(t) for t in tokens if t not in _STOPWORDS]


def _stem(token: str) -> str:
    """A tiny suffix stripper: enough to match 'meetings' with 'meeting'."""
    for suffix in ("ing", "ies", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - nt + 0.5) / (nt + 0.5)) for t, nt in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avgdl) if self.avgdl else 0
            s = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top_k(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda p: p[1], reverse=True)
        return [(i, s) for i, s in ranked[:k] if s > 0]
