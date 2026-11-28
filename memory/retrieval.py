"""Retrieval over stored memories: character-trigram TF-IDF cosine similarity."""
from __future__ import annotations

import math
from collections import Counter

from core.tokenizer import normalize


def _grams(text: str) -> Counter:
    t = " " + normalize(text).lower().strip() + " "
    return Counter(t[i:i + 3] for i in range(max(len(t) - 2, 0)))


def similarity(a: str, b: str) -> float:
    ga, gb = _grams(a), _grams(b)
    dot = sum(ga[g] * gb[g] for g in ga if g in gb)
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


class Retriever:
    def search(self, query: str, items: list[tuple[int, str]], k: int = 3, min_score: float = 0.15):
        """items: [(id, text)]. Returns [(id, text, score)] best first."""
        if not items:
            return []
        grams = {i: _grams(t) for i, t in items}
        df: Counter = Counter()
        for g in grams.values():
            df.update(g.keys())
        n = len(items)
        idf = {g: math.log((n + 1) / (c + 0.5)) + 1 for g, c in df.items()}
        q = _grams(query)

        def vec(c):
            return {g: v * idf.get(g, 1.0) for g, v in c.items()}

        qv = vec(q)
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for i, t in items:
            dv = vec(grams[i])
            dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            s = sum(v * dv.get(g, 0.0) for g, v in qv.items()) / (qn * dn)
            if s >= min_score:
                scored.append((i, t, s))
        scored.sort(key=lambda r: -r[2])
        return scored[:k]
