"""Finding a tool by intent: the retrieval port for tools, and its default adapter.

``ToolRetriever`` is the seam: given a request and the catalog's cards it
returns the best matches. The default ``HybridToolRetriever`` reuses the
retrieval math the skill search uses (BM25 over name, description and
parameters, fused with embedding cosine by reciprocal-rank fusion when an
``Embedder`` is configured) and keeps what is expensive across calls: the BM25
index per catalog fingerprint and embeddings per card content hash, so a card
is embedded once. An embedder failure falls back to lexical and says so.

This module consumes only the pure retrieval functions and the ``Embedder``
port; it does not touch the skill search or the learner.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.learning.domain.retrieval import (
    Bm25,
    Card,
    cosine,
    ranked,
    rrf,
)
from control_plane.agent.adaptive.learning.ports import Embedder

try:  # optional speed-up; the pure-Python path gives the same ranking
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@dataclasses.dataclass(frozen=True)
class ToolHit:
    name: str
    score: float
    cosine: Optional[float] = None


def tool_card(version: ToolVersion) -> Card:
    """What is ranked for a tool: name, description and its parameters."""
    params = "; ".join(
        f"{key}: {prop.get('description', '')}"
        for key, prop in (version.args_schema.get("properties") or {}).items()
        if isinstance(prop, Mapping)
    )
    text = (
        f"{version.name.replace('_', ' ')}. {version.description}\nParameters: {params}"
    )
    return Card(version.name, version.name.replace("_", " "), text, version.hash)


class ToolRetriever(ABC):
    @abstractmethod
    async def search(
        self, query: str, versions: Mapping[str, ToolVersion], k: int
    ) -> list[ToolHit]:
        """The ``k`` best tools of ``versions`` for ``query``, best first."""


class HybridToolRetriever(ToolRetriever):
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        *,
        lex_weight: float = 0.5,
        emb_weight: float = 1.0,
        rrf_k: int = 10,
        batch: int = 256,
    ) -> None:
        self.embedder = embedder
        self.lex_weight, self.emb_weight, self.rrf_k = lex_weight, emb_weight, rrf_k
        self.batch = batch
        self._vectors: dict[str, list[float]] = {}
        self._bm25: Optional[tuple[tuple, Bm25]] = None
        self._matrix: Optional[tuple[tuple, list[str], Any]] = None
        self.last_mode = "lexical"

    @staticmethod
    def _fingerprint(versions: Mapping[str, ToolVersion]) -> tuple:
        return (
            len(versions),
            hash(frozenset((n, v.hash) for n, v in versions.items())),
        )

    def _cosines(
        self, qvec: list[float], versions: Mapping[str, ToolVersion]
    ) -> dict[str, float]:
        """Cosine of the query to every tool. With numpy (a dependency of the
        service already) one matrix product; without it, the pure loop."""
        if np is None:
            return {
                name: cosine(qvec, self._vectors[v.hash])
                for name, v in versions.items()
            }
        fingerprint = self._fingerprint(versions)
        if self._matrix is None or self._matrix[0] != fingerprint:
            names = sorted(versions)
            m = np.array(
                [self._vectors[versions[n].hash] for n in names], dtype=np.float32
            )
            norms = np.linalg.norm(m, axis=1, keepdims=True)
            self._matrix = (fingerprint, names, m / np.where(norms == 0, 1, norms))
        _, names, m = self._matrix
        q = np.array(qvec, dtype=np.float32)
        norm = float(np.linalg.norm(q)) or 1.0
        return dict(zip(names, (m @ (q / norm)).tolist()))

    def _index(self, versions: Mapping[str, ToolVersion]) -> Bm25:
        fingerprint = self._fingerprint(versions)
        if self._bm25 is None or self._bm25[0] != fingerprint:
            cards = [tool_card(v) for _, v in sorted(versions.items())]
            self._bm25 = (fingerprint, Bm25(cards))
        return self._bm25[1]

    async def _vectors_for(self, versions: Mapping[str, ToolVersion]) -> bool:
        assert self.embedder is not None
        missing = [
            (key, tool_card(v))
            for key, v in sorted(versions.items())
            if v.hash not in self._vectors
            for key in [v.hash]
        ]
        for start in range(0, len(missing), self.batch):
            chunk = missing[start : start + self.batch]
            vectors = await self.embedder.embed([card.text for _, card in chunk])
            for (key, _), vector in zip(chunk, vectors):
                self._vectors[key] = vector
        return True

    async def search(
        self, query: str, versions: Mapping[str, ToolVersion], k: int
    ) -> list[ToolHit]:
        if not versions or not query.strip():
            return []
        lex = self._index(versions).scores(query)
        rankings = [(self.lex_weight, ranked(lex, positive_only=True))]
        cos: dict[str, float] = {}
        self.last_mode = "lexical"
        if self.embedder is not None:
            try:
                await self._vectors_for(versions)
                (qvec,) = await self.embedder.embed([query])
                cos = self._cosines(qvec, versions)
                rankings.append((self.emb_weight, ranked(cos)[: max(k * 20, 100)]))
                self.last_mode = "hybrid"
            except Exception:  # embeddings never fail a search
                cos = {}
                self.last_mode = "lexical (embedder failed)"
        fused = rrf(rankings, self.rrf_k)[:k]
        return [ToolHit(name, score, cos.get(name)) for name, score in fused]


__all__ = ["HybridToolRetriever", "ToolHit", "ToolRetriever", "tool_card"]
