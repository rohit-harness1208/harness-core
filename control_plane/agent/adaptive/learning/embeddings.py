"""``ConnectorEmbedder``: the ``Embedder`` port over ``connectors/llm`` (OpenAI
direct or the configured embeddings deployment; never the big-model path).
The index around it (cache by content hash, model-change reindex) is in
``embedding_index.py``:

- vectors cached by the card's CONTENT hash (a skill is embedded once, however
  many times it is searched; a changed skill has a new hash and is re-embedded);
- model changes: vectors from another model live in another space, so when the
  embedder's ``model_id`` (or the vector size) changes, every cached vector is
  dropped and rebuilt on demand (counted in ``reindexes``);
- an optional on-disk cache (``FileVectorCache``) so a restart or an
  evaluation does not pay for the same text twice;
- a small query cache and exact accounting (texts embedded, provider tokens).
"""

from __future__ import annotations

from typing import Optional, Sequence

from control_plane.agent.adaptive.learning.ports import Embedder
from control_plane.config import get_settings
from control_plane.connectors.llm.embeddings import aembed_many

DEFAULT_MODEL = "text-embedding-3-small"
#: list price of text-embedding-3-small, USD per 1M input tokens
PRICE_PER_M = 0.02


class ConnectorEmbedder(Embedder):
    def __init__(self, model: str = DEFAULT_MODEL, *, batch: int = 256) -> None:
        self.model_id = model
        self.batch = batch
        self.tokens = 0
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors, used = await aembed_many(
            get_settings(), self.model_id, list(texts), self.batch
        )
        self.tokens += used
        self.calls += 1
        return vectors

    @property
    def usd(self) -> float:
        return self.tokens * PRICE_PER_M / 1e6


def default_embedder(model: str = DEFAULT_MODEL) -> Optional[Embedder]:
    """The deployment's embedder, or None when no embeddings credentials are
    configured (retrieval then stays lexical and says so)."""
    settings = get_settings()
    if not settings.orchestration.openai_api_key and not (
        settings.llm.embeddings_url and settings.llm.embeddings_api_key
    ):
        return None
    return ConnectorEmbedder(model)


__all__ = [
    "ConnectorEmbedder",
    "DEFAULT_MODEL",
    "PRICE_PER_M",
    "default_embedder",
]
