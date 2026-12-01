"""
Session Search Service

Provides comprehensive search functionality for user sessions with filtering and querying capabilities.

Features:
- Filter by date range (created/updated)
- Filter by conversation type (text, post_call, voice)
- Query search across:
  - Session titles
  - Full conversation content
  - Session summaries
  - HCP names mentioned
  - Documents referenced
- Pagination support
- Highlighting of search terms
- User-scoped search (security)

The search backend is resolved per tenant, as the old
``libs.tenant_contract.registry.get_session_search_provider`` did: a client whose
pack registers a ``SessionSearchProvider`` (e.g. a PostgreSQL full-text search)
uses it, and every other tenant falls back to the default AWS OpenSearch
Serverless backend.
The response contract is identical across backends.

Copied from ``session/services/session_search_service.py``. Changes:
- ``fastapi.HTTPException`` (not allowed outside ``api/``) became
  ``SessionSearchError`` with the same status and detail; the route raises the
  same ``HTTPException`` from it.
- The registry's built-in OpenSearch default is swapped for this feature's copy
  (``default_session_search``, on ``connectors.search``); a client's own
  provider comes from its pack (``client_extensions``), chosen as the old
  registry chose it (client packs step 1). A provider's
  ``SearchUnavailableError`` (this feature's, which client packs raise through
  the sdk) gives the 503.
"""

from datetime import datetime
from typing import Any, Dict, List

from libs.logging.logging import get_logger

from control_plane.features.conversations.domain.errors import (
    SessionSearchError as HTTPException,
)
from control_plane.features.conversations.domain.session_search import (
    SearchUnavailableError,
    SessionSearchProvider,
)
from control_plane.features.conversations.services.default_session_search import (
    OpenSearchSessionSearchProvider,
)
from control_plane.tenancy import client_extensions, resolve_client_alias

logger = get_logger(__name__)


def _session_search_provider(tenant_name: str | None):
    """The tenant's client's own provider, else this feature's OpenSearch default.

    The old registry's choice: a blank tenant gets the default; an alias of any
    client means that client; a client whose pack registers no provider gets the
    default; a name that is no client raises the old ``ModuleNotFoundError``.
    """
    normalized = str(tenant_name or "").strip().lower()
    if not normalized:
        return OpenSearchSessionSearchProvider()
    provider = client_extensions(resolve_client_alias(normalized)).get(
        SessionSearchProvider, None
    )
    return provider if provider is not None else OpenSearchSessionSearchProvider()


def build_pagination(page: int, page_size: int, total_results: int) -> Dict[str, Any]:
    """Pagination block shared by /session/search and /v2/session."""
    total_pages = (total_results + page_size - 1) // page_size
    has_next = page < total_pages
    has_prev = page > 1
    return {
        "current_page": page,
        "page_size": page_size,
        "total_results": total_results,
        "total_pages": total_pages,
        "has_next_page": has_next,
        "has_previous_page": has_prev,
        "next_page": page + 1 if has_next else None,
        "previous_page": page - 1 if has_prev else None,
    }


class SessionSearchService:
    """Service for searching user sessions with advanced filtering and querying."""

    @staticmethod
    async def search_sessions(
        tam_user_id: str,
        query: str = "",
        session_types: List[str] = None,
        date_from: str = None,
        date_to: str = None,
        page: int = 1,
        page_size: int = 20,
        user_id: str = None,
        tenant_name: str = None,
    ) -> Dict[str, Any]:
        """
        Search sessions with comprehensive filtering and pagination.

        Args:
            user_id
            tam_user_id: TAM user ID for security filtering
            query: Search query for titles, content, summaries, HCPs, documents
            session_types: List of session types to filter by (text, voice, post_call)
            date_from: ISO date string for filtering sessions created after this date
            date_to: ISO date string for filtering sessions created before this date
            page: Page number (1-based)
            page_size: Number of results per page (max 100)
            tenant_name: Tenant identifier used to resolve the search backend
                provider. Defaults to the OpenSearch backend when unset/unknown.

        Returns:
            Dict containing search results, pagination info, and metadata
        """
        try:
            # Validate pagination parameters
            page = max(1, page)
            page_size = min(
                10000, max(1, page_size)
            )  # Increased limit to 10000 for returning all items
            offset = (page - 1) * page_size

            # Parse date filters
            date_from_parsed = None
            date_to_parsed = None

            if date_from:
                try:
                    date_from_parsed = datetime.fromisoformat(
                        date_from.replace("Z", "+00:00")
                    )
                except ValueError:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid date_from format: {date_from}. Use ISO format (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
                    )

            if date_to:
                try:
                    date_to_parsed = datetime.fromisoformat(
                        date_to.replace("Z", "+00:00")
                    )
                except ValueError:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid date_to format: {date_to}. Use ISO format (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
                    )

            # Validate session types
            valid_session_types = {"text", "voice", "post_call"}
            if session_types:
                invalid_types = [
                    t for t in session_types if t not in valid_session_types
                ]
                if invalid_types:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid session types: {invalid_types}. Valid types: {list(valid_session_types)}",
                    )

            logger.debug(
                f"Searching sessions for user {tam_user_id}",
                extra={
                    "tam_user_id": tam_user_id,
                    "query": query,
                    "session_types": session_types,
                    "date_from": date_from,
                    "date_to": date_to,
                    "page": page,
                    "page_size": page_size,
                },
            )

            # Resolve the tenant's search backend (defaults to OpenSearch) and run
            # the search. The provider returns the legacy OpenSearch-shaped result,
            # so the response formatting below is backend-agnostic.
            provider = _session_search_provider(tenant_name)
            try:
                search_result = await provider.search(
                    user_id=user_id,
                    tam_user_id=tam_user_id,
                    query=query,
                    session_types=session_types,
                    date_from=date_from_parsed,
                    date_to=date_to_parsed,
                    limit=page_size,
                    offset=offset,
                )
            except SearchUnavailableError as e:
                logger.error(f"Search failed for user {tam_user_id}: {e}")
                raise HTTPException(
                    status_code=503, detail="Search service temporarily unavailable"
                )

            total_results = search_result.get("total", 0)

            # Format the response
            response = {
                "results": search_result.get("hits", []),
                "pagination": build_pagination(page, page_size, total_results),
                "search_metadata": {
                    "query": query,
                    "session_types": session_types,
                    "date_from": date_from,
                    "date_to": date_to,
                    "search_time_ms": search_result.get("took", 0),
                    "max_score": search_result.get("max_score"),
                },
                "filters_applied": {
                    "has_query": bool(query and query.strip()),
                    "has_type_filter": bool(session_types),
                    "has_date_filter": bool(date_from or date_to),
                },
            }

            logger.debug(
                f"Search completed for user {tam_user_id}",
                extra={
                    "tam_user_id": tam_user_id,
                    "total_results": total_results,
                    "returned_results": len(search_result.get("hits", [])),
                    "search_time_ms": search_result.get("took", 0),
                },
            )

            return response

        except HTTPException:
            raise
        except Exception as e:
            logger.error(
                f"Unexpected error in session search for user {tam_user_id}: {e}",
                extra={"tam_user_id": tam_user_id, "error": str(e)},
            )
            raise HTTPException(
                status_code=500, detail="An unexpected error occurred during search"
            )
