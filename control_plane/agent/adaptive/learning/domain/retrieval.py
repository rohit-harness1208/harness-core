"""Retrieval math: BM25 lexical ranking, cosine, reciprocal-rank fusion.

Pure. This is information retrieval over skill cards, not agent logic: it
ranks text, and which skill an agent uses is still the model's decision.
Order of operations (tested): FILTER the candidates first, RANK what remains,
so a skill the caller may not use never takes a top-k slot.
"""

from __future__ import annotations

import dataclasses
import math
import re
import unicodedata
from typing import Mapping, Optional, Sequence

_TOKEN = re.compile(r"[^\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text.lower())
    return [t for t in _TOKEN.split(folded) if len(t) > 1]


@dataclasses.dataclass(frozen=True)
class Card:
    """What is ranked for one skill (never the whole body)."""

    id: str
    name: str
    text: str
    content_hash: str


def card_text(
    name: str,
    description: str,
    when_to_use: str,
    tags: Sequence[str],
    body: str = "",
) -> str:
    """What is ranked for a skill: its header and the start of its body (the
    body carries the words a request actually uses, like field and stage names)."""
    head = f"{name}. {description}\nUse when: {when_to_use}\nTags: {', '.join(tags)}"
    return f"{head}\n{body[:1500]}" if body else head


class Bm25:
    """Okapi BM25 over a fixed set of cards. The name and tags are repeated to
    weight them above the long text."""

    def __init__(self, cards: Sequence[Card], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs: dict[str, tuple[dict[str, int], int]] = {}
        for card in cards:
            tokens = tokenize(f"{card.name} {card.name} {card.text}")
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            self.docs[card.id] = (tf, len(tokens))
        self.avg = (
            (sum(n for _, n in self.docs.values()) / len(self.docs))
            if self.docs
            else 1.0
        )

    def scores(
        self, query: str, only: Optional[Sequence[str]] = None
    ) -> dict[str, float]:
        ids = list(only) if only is not None else list(self.docs)
        pool = [self.docs[i] for i in ids if i in self.docs]
        n = len(pool) or 1
        terms = set(tokenize(query))
        df = {t: sum(1 for tf, _ in pool if t in tf) for t in terms}
        out: dict[str, float] = {}
        for doc_id in ids:
            if doc_id not in self.docs:
                continue
            tf, length = self.docs[doc_id]
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                score += (
                    idf
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1.0)))
                )
            out[doc_id] = score
        return out

    def coverage(
        self, query: str, only: Optional[Sequence[str]] = None
    ) -> dict[str, float]:
        """Share of the query's term weight (idf) that each card matches, in
        0..1: an absolute relevance signal that BM25's raw score is not."""
        ids = list(only) if only is not None else list(self.docs)
        pool = [self.docs[i] for i in ids if i in self.docs]
        n = len(pool) or 1
        terms = set(tokenize(query))
        weight: dict[str, float] = {}
        for term in terms:
            df = sum(1 for tf, _ in pool if term in tf)
            weight[term] = math.log(1 + (n - df + 0.5) / (df + 0.5)) if df else 0.0
        total = sum(weight.values())
        # words no card contains say nothing about relevance; count them at the
        # corpus-wide maximum so a query of unknown words does not look covered
        unseen = sum(1 for t in terms if weight[t] == 0.0)
        ceiling = math.log(1 + (n + 0.5) / 0.5)
        total += unseen * ceiling
        out: dict[str, float] = {}
        for doc_id in ids:
            if doc_id not in self.docs:
                continue
            tf, _ = self.docs[doc_id]
            got = sum(weight[t] for t in terms if t in tf)
            out[doc_id] = got / total if total else 0.0
        return out


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def ranked(scores: Mapping[str, float], *, positive_only: bool = False) -> list[str]:
    items = [(i, s) for i, s in scores.items() if not positive_only or s > 0]
    return [i for i, _ in sorted(items, key=lambda p: (-p[1], p[0]))]


def rrf(
    rankings: Sequence[tuple[float, Sequence[str]]], k: int = 10
) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion of weighted rankings (ties broken by id)."""
    fused: dict[str, float] = {}
    for weight, order in rankings:
        for rank, doc_id in enumerate(order):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank + 1)
    return sorted(fused.items(), key=lambda p: (-p[1], p[0]))


def minmax(scores: Mapping[str, float]) -> dict[str, float]:
    """Scores scaled to 0..1 over the candidates (all equal -> all 0)."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    span = hi - lo
    return {i: ((s - lo) / span if span else 0.0) for i, s in scores.items()}


def fuse_scores(
    lexical: Mapping[str, float], semantic: Mapping[str, float], emb_weight: float
) -> list[tuple[str, float]]:
    """Weighted sum of min-max scaled scores (``emb_weight`` on the semantic
    one, ``1 - emb_weight`` on BM25); ties broken by id."""
    lex, sem = minmax(lexical), minmax(semantic)
    ids = set(lex) | set(sem)
    fused = {
        i: (1 - emb_weight) * lex.get(i, 0.0) + emb_weight * sem.get(i, 0.0)
        for i in ids
    }
    return sorted(fused.items(), key=lambda p: (-p[1], p[0]))


__all__ = [
    "Bm25",
    "Card",
    "card_text",
    "cosine",
    "fuse_scores",
    "minmax",
    "ranked",
    "rrf",
    "tokenize",
]
