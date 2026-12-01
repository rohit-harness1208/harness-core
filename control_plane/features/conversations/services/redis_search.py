# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor.
"""
Redis Search Service - Complete POC implementation for session search functionality.

This is a proof-of-concept that demonstrates Redis search capabilities similar to OpenSearch.
It includes client management, CRUD operations, and search functionality all in one file.

Features:
- Redis connection management with optional authentication
- Session data indexing with RediSearch
- Full-text search with filtering and pagination
- Health monitoring and error handling
- Compatible interface with OpenSearch service

Dependencies:
- redis[hiredis] for Redis client
- redisearch for search capabilities (or redis-py with search support)

Copied from ``libs/search/redis_search_service.py``. Changes: ``REDIS_URL``,
``ENVIRONMENT`` and ``PRODUCT_CODE`` come from Settings, whose defaults differ
from the old getenv ones (REDIS_URL unset was None, now
``redis://localhost:6379/0``); the tenant in the index name is the
deployment's data tenant (``tenant_key()``), not ``TENANT_NAME``. Unused either way.
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


def escape_redis_value(value: str) -> str:
    """Escape special characters in Redis search values."""
    if not value:
        return value

    # Escape special Redis search characters
    # Hyphens in UUIDs, @ symbols, colons, etc.
    return (
        str(value)
        .replace("\\", "\\\\")  # Escape backslashes first
        .replace("-", "\\-")  # Escape hyphens (common in UUIDs)
        .replace("@", "\\@")  # Escape @ symbols
        .replace(":", "\\:")  # Escape colons
        .replace("(", "\\(")  # Escape parentheses
        .replace(")", "\\)")
        .replace("[", "\\[")  # Escape brackets
        .replace("]", "\\]")
        .replace("{", "\\{")  # Escape braces
        .replace("}", "\\}")
        .replace("|", "\\|")  # Escape pipe
        .replace("&", "\\&")  # Escape ampersand
        .replace("!", "\\!")  # Escape exclamation
        .replace("*", "\\*")  # Escape asterisk
        .replace("?", "\\?")  # Escape question mark
        .replace("~", "\\~")  # Escape tilde
        .replace("^", "\\^")  # Escape caret
        .replace("+", "\\+")  # Escape plus
        .replace("=", "\\=")  # Escape equals
        .replace("<", "\\<")  # Escape less than
        .replace(">", "\\>")  # Escape greater than
    )


def escape_redis_text_query(query: str) -> str:
    """Escape special characters in Redis text search queries while preserving wildcards."""
    if not query:
        return query

    # Escape special characters but allow * for wildcards and preserve spaces
    return (
        str(query)
        .replace("\\", "\\\\")  # Escape backslashes first
        .replace("@", "\\@")  # Escape @ symbols
        .replace(":", "\\:")  # Escape colons
        .replace("(", "\\(")  # Escape parentheses
        .replace(")", "\\)")
        .replace("[", "\\[")  # Escape brackets
        .replace("]", "\\]")
        .replace("{", "\\{")  # Escape braces
        .replace("}", "\\}")
        .replace("|", "\\|")  # Escape pipe
        .replace("&", "\\&")  # Escape ampersand
        .replace("!", "\\!")  # Escape exclamation
        .replace("?", "\\?")  # Escape question mark
        .replace("~", "\\~")  # Escape tilde
        .replace("^", "\\^")  # Escape caret
        .replace("+", "\\+")  # Escape plus
        .replace("=", "\\=")  # Escape equals
        .replace("<", "\\<")  # Escape less than
        .replace(">", "\\>")  # Escape greater than
        .replace("-", "\\-")  # Escape hyphens
        # Note: We intentionally don't escape * to allow wildcard searches
        # Note: We preserve spaces for phrase searches
    )


# Try to import Redis with proper error handling
try:
    import redis
    from redis.commands.search import Search
    from redis.commands.search.field import NumericField, TagField, TextField
    from redis.commands.search.index_definition import IndexDefinition, IndexType
    from redis.commands.search.query import Query

    REDIS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Redis search not available: {e}")
    REDIS_AVAILABLE = False

    # Create dummy classes to prevent import errors
    class Redis:
        def __init__(self, *args, **kwargs):
            pass

    class Search:
        def __init__(self, *args, **kwargs):
            pass

    class TextField:
        def __init__(self, *args, **kwargs):
            pass

    class NumericField:
        def __init__(self, *args, **kwargs):
            pass

    class TagField:
        def __init__(self, *args, **kwargs):
            pass

    class IndexDefinition:
        def __init__(self, *args, **kwargs):
            pass

    class IndexType:
        JSON = "JSON"

    class Query:
        def __init__(self, *args, **kwargs):
            pass


class RedisSearchClient:
    """Redis client for search operations with connection management."""

    def __init__(self):
        self.client: Optional[redis.Redis] = None
        self.search_client: Optional[Search] = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize Redis client with connection pooling."""
        if not REDIS_AVAILABLE:
            logger.warning("Redis library not available, search functionality disabled")
            return

        # Get Redis configuration from environment (prefer REDIS_URL like streaming service)
        redis_url = get_settings().redis.url

        try:
            self.client = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_timeout=30,
                socket_connect_timeout=30,
                health_check_interval=30,
            )
            logger.debug("Redis client initialized using REDIS_URL")

            # Test connection
            self.client.ping()

            # Initialize search client (will be set per index in CRUD)
            self.search_client = None

            logger.debug("Redis search client initialized successfully")

        except redis.ConnectionError as conn_error:
            logger.warning(f"Redis connection failed: {conn_error}")
            self.client = None
            self.search_client = None
        except Exception as init_error:
            logger.error(f"Failed to initialize Redis client: {init_error}")
            self.client = None
            self.search_client = None

    def get_client(self) -> Optional[redis.Redis]:
        """Get the Redis client instance."""
        return self.client

    def is_available(self) -> bool:
        """Check if Redis client is available and connected."""
        return self.client is not None

    def ping(self) -> bool:
        """Test the connection to Redis."""
        if not self.client:
            return False
        try:
            return self.client.ping()
        except Exception as e:
            logger.error(f"Redis ping failed: {e}")
            return False


class RedisSearchCRUD:
    """Redis Search CRUD operations for session search functionality."""

    def __init__(self, client: RedisSearchClient):
        self.client = client
        deployment = get_settings().deployment
        environment = deployment.environment
        # The session index holds the data tenant's sessions.
        tenant_name = tenant_key()
        product_code = deployment.product_code

        self.index_name = f"{environment}:{tenant_name}:{product_code}:session:search"
        self.key_prefix = f"{environment}:{tenant_name}:{product_code}:session:"

        # Create search client with specific index name
        redis_client = self.client.get_client()
        if redis_client:
            self.search_client = Search(redis_client, self.index_name)
        else:
            self.search_client = None

        self._ensure_index_exists()

    def _ensure_index_exists(self):
        """Ensure the session search index exists with proper schema."""
        if not self.search_client:
            return

        try:
            # Check if index exists
            self.search_client.info()
            logger.debug(f"Redis search index {self.index_name} already exists")
        except Exception:  # noqa: S110
            # Index doesn't exist, create it
            try:
                # Define search schema
                schema = [
                    TextField("$.user_id", as_name="user_id"),
                    TextField("$.session_id", as_name="session_id"),
                    TagField("$.tam_user_id", as_name="tam_user_id"),
                    TextField("$.tam_name", as_name="tam_name", weight=1.0),
                    TagField("$.session_type", as_name="session_type"),
                    TextField("$.session_title", as_name="session_title", weight=3.0),
                    NumericField(
                        "$.session_created_timestamp",
                        as_name="session_created_timestamp",
                    ),
                    NumericField(
                        "$.session_updated_timestamp",
                        as_name="session_updated_timestamp",
                    ),
                    TextField(
                        "$.conversation_content",
                        as_name="conversation_content",
                        weight=2.0,
                    ),
                    TextField(
                        "$.session_summary", as_name="session_summary", weight=2.0
                    ),
                    TextField("$.hcp_names", as_name="hcp_names", weight=1.5),
                    TextField("$.document_names", as_name="document_names"),
                    NumericField(
                        "$.indexed_at_timestamp", as_name="indexed_at_timestamp"
                    ),
                ]

                # Create index definition for JSON documents
                definition = IndexDefinition(
                    prefix=[self.key_prefix], index_type=IndexType.JSON
                )

                # Create the index
                self.search_client.create_index(fields=schema, definition=definition)

                logger.debug(f"Created Redis search index: {self.index_name}")

            except Exception as create_error:
                logger.error(f"Failed to create Redis search index: {create_error}")

    def index_session_data(
        self,
        user_id: str,
        session_id: str,
        tam_user_id: str,
        tam_name: str,
        session_type: str,
        session_title: str,
        session_created_date: datetime,
        session_updated_date: datetime,
        conversation_content: str = "",
        session_summary: str = "",
        hcp_names: List[str] = None,
        document_names: List[str] = None,
    ) -> bool:
        """
        Index session data for search in Redis.

        Args:
            user_id: User ID
            session_id: Unique session identifier
            tam_user_id: TAM user ID who owns the session
            tam_name: Human-readable TAM name
            session_type: Type of session (text, voice, post_call)
            session_title: User-friendly session title
            session_created_date: When session was created
            session_updated_date: When session was last updated
            conversation_content: Full conversation text for search
            session_summary: Generated session summary
            hcp_names: List of HCP names mentioned
            document_names: List of documents referenced

        Returns:
            bool: True if indexing successful, False otherwise
        """
        client = self.client.get_client()
        if not client:
            logger.warning("Redis client not available, skipping indexing")
            return False

        try:
            # Prepare the document
            document = {
                "user_id": user_id,
                "session_id": session_id,
                "tam_user_id": tam_user_id,
                "tam_name": tam_name,
                "session_type": session_type,
                "session_title": session_title,
                "session_created_date": session_created_date.isoformat(),
                "session_updated_date": session_updated_date.isoformat(),
                "session_created_timestamp": session_created_date.timestamp(),
                "session_updated_timestamp": session_updated_date.timestamp(),
                "conversation_content": conversation_content,
                "session_summary": session_summary,
                "hcp_names": " ".join(hcp_names or []),  # Join for text search
                "document_names": " ".join(document_names or []),
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "indexed_at_timestamp": datetime.now(timezone.utc).timestamp(),
            }

            # Store as JSON document
            key = f"{self.key_prefix}{session_id}"
            client.json().set(key, "$", document)

            logger.debug(
                f"Successfully indexed session {session_id} in Redis",
                extra={
                    "session_id": session_id,
                    "tam_user_id": tam_user_id,
                    "session_type": session_type,
                    "key": key,
                },
            )
            return True

        except redis.ConnectionError as conn_error:
            logger.warning(
                f"Redis connection issue while indexing session {session_id}: {conn_error}"
            )
            return False
        except Exception as index_error:
            logger.error(
                f"Failed to index session {session_id} in Redis: {index_error}",
                extra={
                    "session_id": session_id,
                    "tam_user_id": tam_user_id,
                    "error": str(index_error),
                },
            )
            return False

    def search_sessions(
        self,
        user_id: str,
        tam_user_id: str,
        query: str = "",
        session_types: List[str] = None,
        date_from: datetime = None,
        date_to: datetime = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Search sessions with filtering and pagination using Redis Search.

        Args:
            user_id: User ID to filter by (security)
            tam_user_id: TAM user ID to filter by (security)
            query: Search query for title and content
            session_types: List of session types to filter by
            date_from: Filter sessions created after this date
            date_to: Filter sessions created before this date
            limit: Number of results to return
            offset: Number of results to skip

        Returns:
            Dict containing search results and metadata
        """
        if not self.search_client:
            logger.warning("Redis search client not available")
            return {"hits": [], "total": 0, "error": "Search service unavailable"}

        try:
            # Build Redis search query
            query_parts = []

            # Security filters - always filter by user_id and tam_user_id
            escaped_user_id = escape_redis_value(str(user_id))
            query_parts.append(f"@user_id:{{{escaped_user_id}}}")
            # escaped_tam_user_id = escape_redis_value(str(tam_user_id))
            # query_parts.append(f"@tam_user_id:{{{escaped_tam_user_id}}}")

            # Add session type filter
            if session_types:
                type_filter = "|".join(session_types)
                query_parts.append(f"@session_type:{{{type_filter}}}")

            # Add date range filter
            if date_from or date_to:
                min_timestamp = date_from.timestamp() if date_from else "-inf"
                max_timestamp = date_to.timestamp() if date_to else "+inf"
                query_parts.append(
                    f"@session_created_timestamp:[{min_timestamp} {max_timestamp}]"
                )

            # Add text search query
            if query:
                # Escape special characters for text search while preserving wildcards
                escaped_query = escape_redis_text_query(query)
                text_query = f"(@session_title:{escaped_query}*|@conversation_content:{escaped_query}*|@session_summary:{escaped_query}*|@hcp_names:{escaped_query}*|@document_names:{escaped_query}*)"
                query_parts.append(text_query)

            # Combine all query parts
            if query_parts:
                redis_query = " ".join(query_parts)
            else:
                redis_query = "*"  # Match all if no specific filters

            # Create search query object
            search_query = (
                Query(redis_query)
                .paging(offset, limit)
                .sort_by("session_updated_timestamp", asc=False)
            )

            # Execute search
            search_result = self.search_client.search(query=search_query)

            # Process results
            hits = []
            for doc in search_result.docs:
                # Parse the JSON document
                session_data = json.loads(doc.json)

                # Clean up timestamp fields for response
                session_data.pop("session_created_timestamp", None)
                session_data.pop("session_updated_timestamp", None)
                session_data.pop("indexed_at_timestamp", None)
                session_data.pop("conversation_content", None)

                # Convert hcp_names and document_names back to lists if needed
                if isinstance(session_data.get("hcp_names"), str):
                    session_data["hcp_names"] = (
                        session_data["hcp_names"].split()
                        if session_data["hcp_names"]
                        else []
                    )
                if isinstance(session_data.get("document_names"), str):
                    session_data["document_names"] = (
                        session_data["document_names"].split()
                        if session_data["document_names"]
                        else []
                    )

                hits.append(session_data)

            result = {
                "hits": hits,
                "total": search_result.total,
                "max_score": None,  # Redis doesn't provide max score in the same way
                "took": None,  # Redis doesn't provide timing info
            }

            logger.debug(
                f"Redis search completed for user {tam_user_id}",
                extra={
                    "tam_user_id": tam_user_id,
                    "query": query,
                    "redis_query": redis_query,
                    "total_results": result["total"],
                    "returned_results": len(hits),
                },
            )

            return result

        except redis.ConnectionError as conn_error:
            logger.warning(
                f"Redis connection issue during search for user {tam_user_id}: {conn_error}"
            )
            return {"hits": [], "total": 0, "error": str(conn_error)}
        except Exception as search_error:
            logger.error(
                f"Redis search failed for user {tam_user_id}: {search_error}",
                extra={
                    "tam_user_id": tam_user_id,
                    "query": query,
                    "error": str(search_error),
                },
            )
            return {"hits": [], "total": 0, "error": str(search_error)}

    def update_session(self, session_id: str, updates: Dict[str, Any]) -> bool:
        """Update specific fields of a session in the Redis search index."""
        client = self.client.get_client()
        if not client:
            return False

        try:
            key = f"{self.key_prefix}{session_id}"

            # Check if document exists
            if not client.json().get(key):
                logger.warning(f"Session {session_id} not found for update")
                return False

            # Add updated timestamp
            updates["indexed_at"] = datetime.now(timezone.utc).isoformat()
            updates["indexed_at_timestamp"] = datetime.now(timezone.utc).timestamp()

            # Update specific fields in the JSON document
            for field, value in updates.items():
                client.json().set(key, f"$.{field}", value)

            logger.debug(f"Updated session {session_id} in Redis search index")
            return True

        except redis.ConnectionError as conn_error:
            logger.warning(
                f"Redis connection issue while updating session {session_id}: {conn_error}"
            )
            return False
        except Exception as update_error:
            logger.error(
                f"Failed to update session {session_id} in Redis: {update_error}"
            )
            return False

    def delete_session(self, session_id: str) -> bool:
        """Delete a session from the Redis search index."""
        client = self.client.get_client()
        if not client:
            return False

        try:
            key = f"{self.key_prefix}{session_id}"
            result = client.delete(key)

            if result:
                logger.debug(f"Deleted session {session_id} from Redis search index")
                return True
            else:
                logger.warning(f"Session {session_id} not found for deletion")
                return False

        except Exception as delete_error:
            logger.error(
                f"Failed to delete session {session_id} from Redis: {delete_error}"
            )
            return False


class RedisSearchService:
    """
    Unified Redis Search service interface for session search functionality.

    This service provides a compatible interface with OpenSearchService,
    making it easy to switch between Redis and OpenSearch implementations.
    """

    def __init__(self):
        """Initialize the service by setting up Redis client and CRUD operations."""
        logger.debug("Initializing Redis Search service")
        self.client = RedisSearchClient()
        self.crud = RedisSearchCRUD(self.client)

    @property
    def is_available(self) -> bool:
        """Check if the Redis Search service is available."""
        return self.client.is_available()

    def search_sessions(
        self,
        user_id: str,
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

        Compatible interface with OpenSearchService.search_sessions().
        """
        return self.crud.search_sessions(
            user_id=user_id,
            tam_user_id=tam_user_id,
            query=query,
            session_types=session_types,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )

    def index_session_data(
        self,
        user_id: str,
        session_id: str,
        tam_user_id: str,
        tam_name: str,
        session_type: str,
        session_title: str,
        session_created_date: datetime,
        session_updated_date: datetime,
        conversation_content: str = "",
        session_summary: str = "",
        hcp_names: List[str] = None,
        document_names: List[str] = None,
    ) -> bool:
        """
        Index session data for search.

        Compatible interface with OpenSearchService.index_session_data().
        """
        return self.crud.index_session_data(
            user_id=user_id,
            session_id=session_id,
            tam_user_id=tam_user_id,
            tam_name=tam_name,
            session_type=session_type,
            session_title=session_title,
            session_created_date=session_created_date,
            session_updated_date=session_updated_date,
            conversation_content=conversation_content,
            session_summary=session_summary,
            hcp_names=hcp_names,
            document_names=document_names,
        )

    def update_session(self, session_id: str, updates: Dict[str, Any]) -> bool:
        """Update specific fields of a session."""
        return self.crud.update_session(session_id, updates)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session from the search index."""
        return self.crud.delete_session(session_id)

    def health_check(self) -> Dict[str, Any]:
        """Perform a health check on the Redis Search service."""
        try:
            if not self.client.is_available():
                return {
                    "status": "unhealthy",
                    "error": "Redis client not available",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            # Test ping
            if not self.client.ping():
                return {
                    "status": "unhealthy",
                    "error": "Redis ping failed",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            # Test search functionality
            test_result = self.search_sessions(
                user_id="health_check",
                tam_user_id="health_check",
                query="test",
                limit=1,
            )

            if "error" in test_result:
                return {
                    "status": "unhealthy",
                    "error": f"Search test failed: {test_result['error']}",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            return {
                "status": "healthy",
                "index_name": self.crud.index_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        except Exception as health_error:
            return {
                "status": "unhealthy",
                "error": str(health_error),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }


# Global instance for easy import and use
# redis_search_service = RedisSearchService()
