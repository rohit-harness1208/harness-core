"""Finding the entities a question needs among thousands, without trusting vectors alone.

Layers (each one measured separately, see DESIGN.md "catalog"): a lexical index over the entity
text, a vector index over the same text, usage history (past questions and the entities they
used), and join expansion (relations bring in the bridge tables a question needs). The caller's
``allowed`` set is applied BEFORE ranking, so an entity the caller may not read never takes a slot.

The search returns candidates; which of them the agent uses is still the model's decision.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

import numpy as np

from control_plane.agent.adaptive.catalog.domain import (
    Entity,
    fingerprint,
    lexical_form,
)
from control_plane.agent.adaptive.learning.domain.retrieval import (
    Bm25,
    Card,
    ranked,
    rrf,
)
from control_plane.agent.adaptive.learning.embedding_index import EmbeddingIndex
from control_plane.agent.adaptive.learning.ports import Embedder


@dataclasses.dataclass(frozen=True)
class Hit:
    entity: Entity
    score: float
    via: str  # match | history | join


@dataclasses.dataclass
class _Past:
    vector: np.ndarray
    entities: tuple[str, ...]


class CatalogSearch:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        *,
        index: Optional[EmbeddingIndex] = None,
        history_weight: float = 1.5,
        history_max: int = 5000,
    ) -> None:
        self.vectors = index or (EmbeddingIndex(embedder) if embedder else None)
        self.history_weight = history_weight
        self.history_max = history_max
        self._past: list[_Past] = []
        self._entities: dict[str, Entity] = {}
        self._order: list[str] = []
        self._pos: dict[str, int] = {}
        self._bm25: Optional[Bm25] = None
        self._matrix: Optional[np.ndarray] = None
        self._graph: dict[str, list[str]] = {}
        self._fingerprint = ""

    # ---- indexing -------------------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._order)

    async def index(self, entities: Sequence[Entity]) -> bool:
        """(Re)build over ``entities``; a no-op when nothing changed. Returns True if rebuilt."""
        fp = fingerprint(entities)
        if fp == self._fingerprint:
            return False
        self._entities = {e.id: e for e in entities}
        self._order = list(self._entities)
        self._pos = {i: n for n, i in enumerate(self._order)}
        cards = [Card(e.id, e.name, e.text(), e.content_hash) for e in entities]
        self._bm25 = Bm25(
            [
                Card(c.id, lexical_form(c.name), lexical_form(c.text), c.content_hash)
                for c in cards
            ]
        )
        if self.vectors is not None and cards:
            by_id = await self.vectors.card_vectors(cards)
            m = np.array([by_id[i] for i in self._order], dtype=np.float32)
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            self._matrix = m / np.where(norms == 0, 1, norms)
        else:
            self._matrix = None
        self._graph = self._build_graph()
        self._fingerprint = fp
        return True

    def _build_graph(self) -> dict[str, list[str]]:
        by_name: dict[str, list[str]] = {}
        for e in self._entities.values():
            by_name.setdefault(e.name, []).append(e.id)
        graph: dict[str, set[str]] = {i: set() for i in self._entities}
        for e in self._entities.values():
            for r in e.relations:
                for target in by_name.get(r.target, []) + (
                    [r.target] if r.target in self._entities else []
                ):
                    if target != e.id:
                        graph[e.id].add(target)
                        graph[target].add(e.id)
        return {i: sorted(n) for i, n in graph.items()}

    # ---- usage history --------------------------------------------------------------------
    async def record_use(self, question: str, entity_ids: Sequence[str]) -> None:
        """Remember that ``question`` was answered with these entities (the learner calls this)."""
        if self.vectors is None or not entity_ids:
            return
        vec = np.array(await self.vectors.query_vector(question), dtype=np.float32)
        vec /= np.linalg.norm(vec) or 1.0
        self._past.append(_Past(vec, tuple(entity_ids)))
        del self._past[: -self.history_max]

    def _history(self, q: np.ndarray, allowed: set[str]) -> list[str]:
        if not self._past:
            return []
        sims = np.array([p.vector @ q for p in self._past])
        score: dict[str, float] = {}
        for rank, j in enumerate(np.argsort(-sims)[:3]):
            if sims[j] < 0.3:
                break
            for eid in self._past[j].entities:
                if eid in allowed:
                    score[eid] = score.get(eid, 0.0) + 1 / (rank + 1)
        return ranked(score)

    # ---- search ---------------------------------------------------------------------------
    async def search(
        self,
        query: str,
        k: int = 25,
        *,
        allowed: Optional[set[str]] = None,
        expand: bool = True,
    ) -> list[Hit]:
        """Top ``k`` entities for ``query`` (ids or bare names in ``allowed`` limit the pool),
        plus the entities they join to when ``expand`` (so up to ``k + 12`` come back)."""
        if not self._bm25 or not self._order:
            return []
        pool = [
            i
            for i in self._order
            if allowed is None or i in allowed or self._entities[i].name in allowed
        ]
        if not pool:
            return []
        pool_set = set(pool)
        lexical = ranked(
            self._bm25.scores(lexical_form(query), only=pool), positive_only=True
        )[:200]
        rankings: list[tuple[float, Sequence[str]]] = [(1.0, lexical)]
        q = None
        if self.vectors is not None and self._matrix is not None:
            try:
                qv = np.array(await self.vectors.query_vector(query), dtype=np.float32)
            except Exception:  # embeddings unavailable: words only
                qv = None
            if qv is not None:
                q = qv / (np.linalg.norm(qv) or 1.0)
                rows = (
                    [self._pos[i] for i in pool]
                    if len(pool) != len(self._order)
                    else None
                )
                sims = self._matrix @ q if rows is None else self._matrix[rows] @ q
                top = np.argsort(-sims)[:200]
                rankings.append((1.0, [pool[j] for j in top]))
        if q is not None and self._past:
            hist = self._history(q, pool_set)
            if hist:
                rankings.append((self.history_weight, hist))
        fused = rrf(rankings, k=60)
        head = fused[:k]
        hits = [Hit(self._entities[i], s, "match") for i, s in head]
        if expand:
            seen = {h.entity.id for h in hits}
            for h in list(hits[:3]):
                for n in self._graph.get(h.entity.id, [])[:4]:
                    if n not in seen and n in pool_set:
                        hits.append(Hit(self._entities[n], 0.0, "join"))
                        seen.add(n)
        return hits


__all__ = ["CatalogSearch", "Hit"]
