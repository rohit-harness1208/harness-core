"""The one seam a data source implements to be searchable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from control_plane.agent.adaptive.catalog.domain import Entity


class CatalogSource(ABC):
    """Describes what a source holds, as ``Entity`` cards. Implementations decide how: database
    introspection, a business-app's describe API, an OpenAPI document, an existing data catalog."""

    name: str

    @abstractmethod
    async def entities(self, *, allowed: Optional[set[str]] = None) -> Sequence[Entity]:
        """Every entity the caller may see. ``allowed`` (entity names) is applied by the source
        itself, so an entity the caller may not read is never even described."""


class CatalogSourceProvider(ABC):
    """The socket a client pack registers to say which sources the agent can search."""

    @abstractmethod
    def sources(self, tenant_id: str) -> Sequence[CatalogSource]:
        """The tenant's sources (database, business app, API, existing catalog)."""

    def visible(self, context: object) -> Optional[set[str]]:
        """Entity names the caller may see, or None for all. Applied before ranking."""
        return None


__all__ = ["CatalogSource", "CatalogSourceProvider"]
