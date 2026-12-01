# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor.
"""
OpenSearch Service - Unified interface for session search functionality.

This service provides a simplified interface that delegates to the modular components:
- opensearch_client: Connection and client management
- opensearch_crud: CRUD operations for session data
- opensearch_health: Health monitoring and diagnostics

The service maintains backward compatibility while using the new modular architecture.
"""

from datetime import datetime
from typing import Any, Dict, List

from libs.logging.logging import get_logger

from control_plane.connectors.search.crud import get_search
from control_plane.connectors.search.opensearch import get_opensearch_client

logger = get_logger(__name__)


class OpenSearchService:
    """
    Unified OpenSearch service interface for session search functionality.

    This service acts as a facade that delegates operations to the appropriate
    modular components while maintaining a simple, unified API.
    """

    def __init__(self):
        """Initialize the service by ensuring all components are ready."""
        logger.info("Initializing OpenSearch service")

    @property
    def is_available(self) -> bool:
        """Check if the OpenSearch service is available."""
        return get_opensearch_client().is_available()

    # def index_session_data(
    #     self,
    #     user_id: str,
    #     session_id: str,
    #     tam_user_id: str,
    #     tam_name: str,
    #     session_type: str,
    #     session_title: str,
    #     session_created_date: datetime,
    #     session_updated_date: datetime,
    #     conversation_content: str = "",
    #     session_summary: str = "",
    #     hcp_names: List[str] = None,
    #     document_names: List[str] = None,
    # ) -> bool:
    #     """
    #     Index session data for search.
    #
    #     Delegates to opensearch_crud for the actual indexing operation.
    #     """
    #     return opensearch_crud.index_session_data(
    #         session_id=session_id,
    #         tam_user_id=tam_user_id,
    #         tam_name=tam_name,
    #         session_type=session_type,
    #         session_title=session_title,
    #         session_created_date=session_created_date,
    #         session_updated_date=session_updated_date,
    #         conversation_content=conversation_content,
    #         session_summary=session_summary,
    #         hcp_names=hcp_names,
    #         document_names=document_names,
    #     )

    def search_sessions(
        self,
        tam_user_id: str,
        query: str = "",
        session_types: List[str] = None,
        date_from: datetime = None,
        date_to: datetime = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Search sessions with filtering and pagination.

        Delegates to opensearch_crud for the actual search operation.
        """
        return get_search().search_sessions(
            tam_user_id=tam_user_id,
            query=query,
            session_types=session_types,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )


# The old module built a global ``opensearch_service`` at import; nothing used it.
