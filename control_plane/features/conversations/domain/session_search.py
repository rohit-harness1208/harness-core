"""
Abstract contract for tenant session search.

Core code depends only on this interface; concrete backends live elsewhere:
- the default OpenSearch implementation in ``libs.search.default_session_search``
  (used by any tenant that does not ship its own provider), and
- per-tenant implementations under ``libs.tenant_configs.<tenant>.session_search``
  (e.g. a client's PostgreSQL full-text search, for VPCs without OpenSearch).

Every provider returns the same result envelope so the API response contract and
the frontend stay unchanged regardless of backend.

Copied from ``libs/tenant_contract/session_search.py`` (unchanged). Client packs
subclass this copy and raise its ``SearchUnavailableError`` (both through the
sdk), as this feature's OpenSearch default does.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any


class SearchUnavailableError(Exception):
    """Raised by a provider when its search backend is unreachable or errors.

    The session-search service maps this to HTTP 503, preserving the behavior the
    OpenSearch path had when the cluster returned an error.
    """


class SessionSearchProvider(ABC):
    """Tenant-pluggable session search backend.

    A client pack registers its implementation; tenants without one get
    the OpenSearch default (see ``services/session_search.py``).
    """

    @abstractmethod
    async def search(
        self,
        *,
        user_id: str | None,
        tam_user_id: str | None,
        query: str = "",
        session_types: list[str] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Search a user's sessions.

        Both ``user_id`` (PostgreSQL row scope) and ``tam_user_id`` (OpenSearch
        scope) are provided; each backend uses what it needs. Implementations must
        keep results scoped to the requesting user.

        Returns:
            A dict shaped like the legacy OpenSearch result so callers are
            backend-agnostic::

                {"hits": [...], "total": int, "took": int, "max_score": float | None}

        Raises:
            SearchUnavailableError: if the backend is unreachable / errors.
        """
        ...
