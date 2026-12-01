"""
Default session-search provider: AWS OpenSearch Serverless.

This is the backend used by any tenant that does not ship its own
``session_search`` provider — i.e. the original (pre-Postgres) behavior. It wraps
the existing ``opensearch_crud.search_sessions`` and adapts its ``{"error": ...}``
result into ``SearchUnavailableError`` so the service still returns HTTP 503 on a
backend failure.

OpenSearch is imported lazily inside ``search`` so tenants on other backends (e.g.
ClientA/Postgres) carry no OpenSearch dependency.
"""

from datetime import datetime
from typing import Any

from libs.tenant_contract.session_search import (
    SearchUnavailableError,
    SessionSearchProvider,
)


class OpenSearchSessionSearchProvider(SessionSearchProvider):
    """Session search backed by AWS OpenSearch Serverless (the default backend)."""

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
        from libs.search.opensearch_crud import opensearch_crud

        result = opensearch_crud.search_sessions(
            user_id=user_id,
            tam_user_id=tam_user_id,
            query=query,
            session_types=session_types,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )

        if isinstance(result, dict) and "error" in result:
            raise SearchUnavailableError(str(result.get("error")))

        return result
