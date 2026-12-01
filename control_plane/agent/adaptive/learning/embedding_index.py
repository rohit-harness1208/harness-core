"""The vector index of skill retrieval (no network, no SDK): vectors cached by
the card's CONTENT hash, rebuilt when the embedding model (or vector size)
changes, an optional on-disk cache, a small query cache, exact accounting."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

from control_plane.agent.adaptive.learning.domain.retrieval import Card
from control_plane.agent.adaptive.learning.ports import Embedder


class FileVectorCache:
    """``{model: {content_hash: vector}}`` in one JSON file (dev, evaluation)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self, model: str) -> dict[str, list[float]]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return dict(data.get(model, {}))

    def save(self, model: str, vectors: dict[str, list[float]]) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        data[model] = vectors
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)


class EmbeddingIndex:
    def __init__(
        self,
        embedder: Embedder,
        cache: Optional[FileVectorCache] = None,
        *,
        query_cache: int = 256,
    ) -> None:
        self.embedder = embedder
        self.cache = cache
        self.model = embedder.model_id
        self.vectors: dict[str, list[float]] = cache.load(self.model) if cache else {}
        self.queries: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cap = query_cache
        self.reindexes = 0
        self.embedded = 0

    def _check_model(self) -> None:
        if self.embedder.model_id != self.model:
            self.model = self.embedder.model_id
            self.vectors = self.cache.load(self.model) if self.cache else {}
            self.queries.clear()
            self.reindexes += 1

    def _drop_all(self) -> None:
        self.vectors.clear()
        self.queries.clear()
        self.reindexes += 1

    async def card_vectors(self, cards: Sequence[Card]) -> dict[str, list[float]]:
        """``card.id -> vector`` (embedding only what the cache does not hold)."""
        self._check_model()
        need = [c for c in cards if c.content_hash not in self.vectors]
        if need:
            got = await self.embedder.embed([c.text for c in need])
            if len(got) != len(need):
                raise RuntimeError(
                    "the embedder returned a different number of vectors"
                )
            sizes = {len(v) for v in self.vectors.values()}
            if sizes and len(got[0]) not in sizes:
                self._drop_all()  # same model id, other dimensions: rebuild all
                return await self.card_vectors(cards)
            for card, vector in zip(need, got):
                self.vectors[card.content_hash] = vector
            self.embedded += len(need)
            if self.cache:
                self.cache.save(self.model, self.vectors)
        return {c.id: self.vectors[c.content_hash] for c in cards}

    async def query_vector(self, text: str) -> list[float]:
        self._check_model()
        if text in self.queries:
            self.queries.move_to_end(text)
            return self.queries[text]
        (vector,) = await self.embedder.embed([text])
        self.embedded += 1
        self.queries[text] = vector
        while len(self.queries) > self._query_cap:
            self.queries.popitem(last=False)
        return vector


__all__ = ["EmbeddingIndex", "FileVectorCache"]
