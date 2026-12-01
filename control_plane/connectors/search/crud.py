"""OpenSearch reads and writes: session search index, documents, Darwin, PubMed.

Copied from ``libs/search/opensearch_crud.py``. Changes: index names are built
from ``Settings`` (``deployment.environment``, ``search.index_product_code``)
and the deployment's data tenant (``tenant_key()``: the indexes hold that
tenant's data) instead of env reads at import, and the shared
instance is built on first use (``get_search``) instead of at import.
"""

from datetime import datetime, timezone
from functools import cache
from typing import Any, Dict, List, Optional

import requests.exceptions
import urllib3.exceptions
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.search.opensearch import (
    OSConnectionError,
    get_opensearch_client,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


def _index_prefix() -> str:
    """``<environment>-<data tenant>-<product code>``, as the old env-based names."""
    settings = get_settings()
    return (
        f"{settings.deployment.environment}-{tenant_key()}-"
        f"{settings.search.index_product_code}"
    )


class OpenSearchCRUD:
    """OpenSearch CRUD operations for session search functionality."""

    def __init__(self):
        self.index_name = f"{_index_prefix()}-session-search"
        self._ensure_index_exists()

    def _ensure_index_exists(self):
        """Ensure the session search index exists with proper mapping."""
        client = get_opensearch_client().get_client()
        if not client:
            return

        try:
            # Check if index exists
            if not client.indices.exists(index=self.index_name):
                # Create index with mapping
                mapping = {
                    "mappings": {
                        "properties": {
                            "user_id": {"type": "keyword"},
                            "session_id": {"type": "keyword"},
                            "tam_user_id": {"type": "keyword"},
                            "tam_name": {"type": "text", "analyzer": "standard"},
                            "session_type": {"type": "keyword"},
                            "session_title": {
                                "type": "text",
                                "analyzer": "standard",
                                "fields": {"keyword": {"type": "keyword"}},
                            },
                            "session_created_date": {"type": "date"},
                            "session_updated_date": {"type": "date"},
                            "conversation_content": {
                                "type": "text",
                                "analyzer": "standard",
                            },
                            "session_summary": {"type": "text", "analyzer": "standard"},
                            "hcp_names": {
                                "type": "text",
                                "analyzer": "standard",
                                "fields": {"keyword": {"type": "keyword"}},
                            },
                            "document_names": {"type": "text", "analyzer": "standard"},
                            "indexed_at": {"type": "date"},
                        }
                    },
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0,  # Serverless manages replicas
                        "analysis": {
                            "analyzer": {
                                "standard": {
                                    "type": "standard",
                                    "stopwords": "_english_",
                                }
                            }
                        },
                    },
                }

                client.indices.create(index=self.index_name, body=mapping)
                logger.info(f"Created OpenSearch index: {self.index_name}")
            else:
                logger.info(f"OpenSearch index {self.index_name} already exists")

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                f"OpenSearch connection issue during index creation: {str(e)[:100]}..."
            )
        except Exception as e:
            logger.error(f"Failed to ensure index exists: {e}", exc_info=False)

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

        Args:
            user_id: Users ID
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
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available, skipping indexing")
            return False

        try:
            document = {
                "user_id": user_id,
                "session_id": session_id,
                "tam_user_id": tam_user_id,
                "tam_name": tam_name,
                "session_type": session_type,
                "session_title": session_title,
                "session_created_date": session_created_date.isoformat(),
                "session_updated_date": session_updated_date.isoformat(),
                "conversation_content": conversation_content,
                "session_summary": session_summary,
                "hcp_names": hcp_names or [],
                "document_names": document_names or [],
                "indexed_at": datetime.now(timezone.utc).isoformat(),
            }

            # Check if session already exists to avoid duplicates
            search_body = {"query": {"term": {"session_id": session_id}}, "size": 1}
            search_response = client.search(index=self.index_name, body=search_body)
            hits = search_response.get("hits", {}).get("hits", [])

            if hits:
                # Session exists, delete old document and create new one
                # VECTORSEARCH doesn't support doc_as_upsert, so we delete + create
                doc_id = hits[0]["_id"]
                client.delete(index=self.index_name, id=doc_id)
                result = client.index(
                    index=self.index_name,
                    body=document,
                )
                logger.debug(f"Replaced existing session {session_id}")
            else:
                # Session doesn't exist, create new one
                result = client.index(
                    index=self.index_name,
                    body=document,
                )
                logger.debug(f"Created new session {session_id}")

            logger.debug(
                f"Successfully indexed session {session_id}",
                extra={
                    "session_id": session_id,
                    "tam_user_id": tam_user_id,
                    "session_type": session_type,
                    "result": result.get("result"),
                },
            )
            return True

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            # Handle connection errors without full traceback
            logger.warning(
                f"OpenSearch connection issue while indexing session {session_id}: {str(e)[:100]}...",
                extra={
                    "session_id": session_id,
                    "tam_user_id": tam_user_id,
                    "error_type": type(e).__name__,
                },
            )
            return False
        except Exception as e:
            logger.error(
                f"Failed to index session {session_id}: {e}",
                extra={
                    "session_id": session_id,
                    "tam_user_id": tam_user_id,
                    "error": str(e),
                },
                exc_info=False,  # Don't print full traceback for expected errors
            )
            return False

    def search_sessions(
        self,
        tam_user_id: str,
        query: str = "",
        session_types: List[str] = None,
        date_from: datetime = None,
        date_to: datetime = None,
        limit: int = 20,
        offset: int = 0,
        user_id: str = None,
    ) -> Dict[str, Any]:
        """
        Search sessions with filtering and pagination.

        Args:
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
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return {"hits": [], "total": 0, "error": "Search service unavailable"}

        try:
            # Build the search query
            must_clauses = [{"term": {"user_id": user_id}}]  # Security filter

            # Add session type filter
            if session_types:
                must_clauses.append({"terms": {"session_type": session_types}})

            # Add date range filter
            if date_from or date_to:
                date_range = {}
                if date_from:
                    date_range["gte"] = date_from.isoformat()
                if date_to:
                    date_range["lte"] = date_to.isoformat()

                must_clauses.append({"range": {"session_created_date": date_range}})

            # Build query for text search
            if query:
                query_clause = {
                    "multi_match": {
                        "query": query,
                        "fields": [
                            "session_title^3",  # Boost title matches
                            "conversation_content^2",
                            "session_summary^2",
                            "hcp_names^1.5",
                            "document_names",
                        ],
                        "type": "best_fields",
                        "fuzziness": "AUTO",
                    }
                }
                must_clauses.append(query_clause)

            search_query = {"bool": {"must": must_clauses}}

            search_body = {
                "query": search_query,
                "sort": [{"session_updated_date": {"order": "desc"}}],
                "from": offset,
                "size": limit,
                "_source": {
                    "excludes": ["conversation_content"]  # Exclude large text field
                },
                "highlight": {
                    "fields": {
                        "session_title": {},
                        "session_summary": {},
                        "hcp_names": {},
                    }
                },
            }

            # Execute search
            response = client.search(index=self.index_name, body=search_body)

            # Process results
            hits = []
            for hit in response["hits"]["hits"]:
                session_data = hit["_source"]
                # session_id is now part of the document body, not the _id

                # Add highlights if available
                if "highlight" in hit:
                    session_data["highlights"] = hit["highlight"]

                hits.append(session_data)

            result = {
                "hits": hits,
                "total": response["hits"]["total"]["value"],
                "max_score": response["hits"]["max_score"],
                "took": response["took"],
            }

            logger.debug(
                f"Search completed for user {tam_user_id}",
                extra={
                    "tam_user_id": tam_user_id,
                    "query": query,
                    "total_results": result["total"],
                    "returned_results": len(hits),
                },
            )

            return result

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                f"OpenSearch connection issue during search for user {tam_user_id}: {str(e)[:100]}...",
                extra={
                    "tam_user_id": tam_user_id,
                    "query": query,
                    "error_type": type(e).__name__,
                },
            )
            return {"hits": [], "total": 0, "error": str(e)}
        except Exception as e:
            logger.error(
                f"Search failed for user {tam_user_id}: {e}",
                extra={"tam_user_id": tam_user_id, "query": query, "error": str(e)},
                exc_info=False,
            )
            return {"hits": [], "total": 0, "error": str(e)}

    # UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule,
    # review after the refactor.
    def update_session(self, session_id: str, updates: Dict[str, Any]) -> bool:
        """Update specific fields of a session in the search index."""
        client = get_opensearch_client().get_client()
        if not client:
            return False

        try:
            # For VECTORSEARCH type, we need to find the document by session_id and update it
            # First, search for the document
            search_body = {"query": {"term": {"session_id": session_id}}, "size": 1}

            response = client.search(index=self.index_name, body=search_body)
            hits = response.get("hits", {}).get("hits", [])

            if not hits:
                logger.warning(f"Session {session_id} not found for update")
                return False

            doc_id = hits[0]["_id"]

            # Add updated timestamp
            updates["indexed_at"] = datetime.now(timezone.utc).isoformat()

            client.update(
                index=self.index_name,
                id=doc_id,
                body={"doc": updates},
            )
            logger.info(f"Updated session {session_id} in search index")
            return True
        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            # Handle connection errors without full traceback
            logger.warning(
                f"OpenSearch connection issue while updating session {session_id}: {str(e)[:100]}...",
                extra={
                    "session_id": session_id,
                    "error_type": type(e).__name__,
                },
            )
            return False
        except Exception as e:
            logger.error(f"Failed to update session {session_id}: {e}", exc_info=False)
            return False

    def _get_single_source_field(
        self,
        index: str,
        term_field: str,
        term_value: str,
        source_field: str,
        extra_filters: Optional[List[dict]] = None,
        sort: Optional[List[dict]] = None,
    ) -> Optional[str]:
        """
        Fetch a single source field from OpenSearch using a constant_score term query.

        Args:
            index: OpenSearch index name
            term_field: Document field to match on (e.g. "doc_id", "pmid")
            term_value: Value to match
            source_field: The _source field to return
            extra_filters: Additional bool.filter clauses beyond the primary term filter
            sort: Optional sort clauses

        Returns:
            Field value string if found, None otherwise.
        """
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return None

        filters: List[dict] = [{"term": {term_field: term_value}}]
        if extra_filters:
            filters.extend(extra_filters)

        search_body: dict = {
            "size": 1,
            "_source": [source_field],
            "query": {"constant_score": {"filter": {"bool": {"filter": filters}}}},
        }
        if sort:
            search_body["sort"] = sort

        try:
            response = client.search(index=index, body=search_body)
            hits = response.get("hits", {}).get("hits", [])
            if not hits:
                logger.warning(
                    "No document found in %s where %s=%s",
                    index,
                    term_field,
                    term_value,
                )
                return None
            return hits[0].get("_source", {}).get(source_field) or None
        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                "OpenSearch connection issue fetching %s from %s where %s=%s: %s",
                source_field,
                index,
                term_field,
                term_value,
                str(e)[:100],
            )
            return None
        except Exception as e:
            logger.error(
                "Failed to fetch %s from %s where %s=%s: %s",
                source_field,
                index,
                term_field,
                term_value,
                e,
                exc_info=False,
            )
            return None

    def get_document_path_by_id(self, document_id: str) -> Optional[str]:
        """
        Get PDF path for a document from Darwin documents index by document ID.

        Args:
            document_id: The document ID to search for

        Returns:
            PDF path if found, None otherwise
        """
        darwin_index = f"{_index_prefix()}-darwin-documents-v1"
        return self._get_single_source_field(
            index=darwin_index,
            term_field="doc_id",
            term_value=document_id,
            source_field="pdf_path",
            sort=[
                {"_score": {"order": "desc"}},
                {"indexed_at": {"order": "desc"}},
            ],
        )

    def get_unique_darwin_titles(
        self, org_mdm_ids: List[str] = None
    ) -> List[Dict[str, str]]:
        """
        Get unique title-doc_id-org_mdm_id combinations from Darwin documents index.

        Args:
            org_mdm_ids: Optional list of org_mdm_ids to filter by

        Returns:
            List of dictionaries with title, doc_id, and org_mdm_id
        """
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return []

        try:
            # Build the query with optional org_mdm_id filter
            query = {"match_all": {}}
            if org_mdm_ids:
                query = {"terms": {"org_mdm_id": org_mdm_ids}}

            # Aggregation query to get unique title-doc_id-org_mdm_id combinations
            search_body = {
                "size": 0,
                "query": query,
                "aggs": {
                    "unique_title_doc_pairs": {
                        "composite": {
                            "size": 10000,
                            "sources": [
                                {"title": {"terms": {"field": "title.keyword"}}},
                                {"doc_id": {"terms": {"field": "doc_id.keyword"}}},
                                {
                                    "org_mdm_id": {
                                        "terms": {"field": "org_mdm_id.keyword"}
                                    }
                                },
                            ],
                        }
                    }
                },
            }

            # Execute search on darwin-documents index
            darwin_index = f"{_index_prefix()}-darwin-documents-v1"
            response = client.search(index=darwin_index, body=search_body)

            # Extract unique title-doc_id-org_mdm_id combinations from composite aggregation
            title_doc_pairs = []
            aggs = response.get("aggregations", {})
            unique_pairs_agg = aggs.get("unique_title_doc_pairs", {})
            buckets = unique_pairs_agg.get("buckets", [])

            for bucket in buckets:
                key = bucket.get("key", {})
                title = key.get("title")
                doc_id = key.get("doc_id")
                org_mdm_id = key.get("org_mdm_id")

                if title and doc_id and org_mdm_id:
                    title_doc_pairs.append(
                        {
                            "title": title,
                            "doc_id": doc_id,
                            "org_mdm_id": str(org_mdm_id),
                        }
                    )

            logger.debug(
                f"Found {len(title_doc_pairs)} unique title-doc_id-org_mdm_id combinations from Darwin documents"
                + (f" for {len(org_mdm_ids)} org_mdm_ids" if org_mdm_ids else "")
            )
            return title_doc_pairs

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                f"OpenSearch connection issue while getting unique Darwin titles: {str(e)[:100]}...",
                extra={
                    "error_type": type(e).__name__,
                },
            )
            return []
        except Exception as e:
            logger.error(
                f"Failed to get unique Darwin titles: {e}",
                extra={"error": str(e)},
                exc_info=False,
            )
            return []

    def search_unstructured_documents(
        self,
        query_text: str,
        query_embedding: List[float],
        doc_ids: List[str] = None,
        size: int = 7,
        persona: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search unstructured documents using Hybrid Search (Keyword + k-NN).

        Args:
            query_text: Raw text query for lexical (keyword) search
            query_embedding: Embedding vector for the query (3072 dimensions for text-embedding-3-large)
            doc_ids: Optional list of document IDs to filter results
            size: Number of results to return (default: 7)
            persona: Optional user persona to filter results by

        Returns:
            List of matching documents with metadata, ranked by hybrid score
        """
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return []

        try:
            # OVERSAMPLING: Request more results than needed to account for duplicates we will filter out.
            # We fetch 3x the requested size to be safe.
            fetch_size = size * 3

            # Build hybrid search query (BM25 + k-NN)
            search_body = {
                "size": fetch_size,
                "query": {
                    "bool": {
                        "should": [
                            # 1. Keyword Search (BM25)
                            {"match": {"text": {"query": query_text, "boost": 0.1}}},
                            # 2. Vector Search (k-NN)
                            {
                                "knn": {
                                    "embedding": {
                                        "vector": query_embedding,
                                        "k": fetch_size,
                                        "boost": 0.9,
                                    }
                                }
                            },
                        ],
                        "minimum_should_match": 1,
                    }
                },
                "_source": {
                    "excludes": [
                        "embedding"
                    ]  # Exclude large embedding field from response
                },
            }

            filters = []
            if doc_ids:
                filters.append({"terms": {"doc_id.keyword": doc_ids}})

            normalized_persona = (persona or "tam").strip().lower()
            if normalized_persona:
                filters.append({"term": {"personas": normalized_persona}})

            if filters:
                search_body["query"]["bool"]["filter"] = filters

            # Execute search on unstructured-documents index
            unstructured_index = f"{_index_prefix()}-unstructured-documents-v3"
            response = client.search(index=unstructured_index, body=search_body)

            # Process results with deduplication
            results = []
            hits = response.get("hits", {}).get("hits", [])
            seen_content = set()

            logger.debug(
                f"Found {len(hits)} unstructured documents for query (requested size: {size})"
                + (f" filtered by {len(doc_ids)} doc_ids" if doc_ids else "")
                + (f" for persona {normalized_persona}" if normalized_persona else "")
            )

            for hit in hits:
                # STOP CONDITION: Stop once we have collected the requested number of unique results
                if len(results) >= size:
                    break

                source = hit.get("_source", {})

                # DEDUPLICATION LOGIC:
                # Use both the Document Identifier AND Page Number to define uniqueness.
                # This allows multiple hits from the same document if they are on different pages.
                doc_identifier = source.get("doc_id") or source.get("title")
                page_num = source.get("page_number")

                # Create a composite key (tuple is hashable and cleaner than string concatenation)
                unique_key = (doc_identifier, page_num)

                if unique_key in seen_content:
                    continue

                seen_content.add(unique_key)

                result = {
                    "score": hit.get("_score", 0),
                    "doc_id": source.get("doc_id"),
                    "title": source.get("title"),
                    "display_name": source.get("display_name"),
                    "document_name": source.get("document_name"),
                    "file_name": source.get("file_name"),
                    "s3_file_name": source.get("s3_file_name"),
                    "text": source.get("text"),
                    "visual_description": source.get("visual_description"),
                    "full_output": source.get("full_output"),
                    "pdf_path": source.get("pdf_path"),
                    "image_path": source.get("image_path"),
                    "page_number": source.get("page_number"),
                    "is_final": source.get("is_final"),
                    "is_prc_approved": source.get("is_prc_approved"),
                    "is_internal": source.get("is_internal"),
                    "match_found": source.get("match_found"),
                    "brand": source.get("brand"),
                    "personas": source.get("personas"),
                    "indexed_at": source.get("indexed_at"),
                }
                results.append(result)

            return results

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                f"OpenSearch connection issue while searching unstructured documents: {str(e)[:100]}...",
                extra={
                    "error_type": type(e).__name__,
                },
            )
            return []
        except Exception as e:
            logger.error(
                f"Failed to search unstructured documents: {e}",
                extra={"error": str(e)},
                exc_info=False,
            )
            return []

    # AOSS hard-limits terms queries to 65,536 items. Scoped PMID lists regularly
    # exceed this. We use KNN-first + Python post-filter instead: retrieve a
    # candidate set via semantic search (no pre-filter), then discard any chunks
    # whose PMID is not in the allowed set.
    _TERMS_FILTER_LIMIT = 65_536
    # Oversample factor for post-filter mode. AOSS HNSW traversal cost scales
    # steeply with k — k=200 causes 50s+ timeouts. Keep this at 3x the default
    # result size. When post-filtering we need a much larger candidate window so
    # that after discarding out-of-scope hits we still have enough in-scope chunks
    # to satisfy `size`. The multiplier is applied per-query based on `size`.
    _KNN_OVERSAMPLE_FACTOR = 10

    def search_pubmed_articles(
        self,
        query_text: str,
        query_embedding: List[float],
        allowed_pmids: Optional[List[str]],
        size: int = 7,
        since_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search PubMed full-text chunks (abstracts + PDF pages) using hybrid search.

        Access control strategy
        -----------------------
        ``allowed_pmids`` controls the PMID filter applied to the search:

        - ``None`` — no PMID filter; searches the full tenant index.  The index
          is already tenant-scoped (``{env}-{tenant}-{product}-pubmed-articles-v1``),
          so ``None`` is safe and does not leak cross-tenant results.
        - ``[]`` (empty list) — caller explicitly resolved zero matching HCPs;
          returns ``[]`` immediately without hitting OpenSearch.
        - Non-empty list — filter to these PMIDs only.  When the list fits
          within AOSS's terms-filter limit (≤65 536 items) the filter is pushed
          into the query as a pre-filter.  When it exceeds the limit we fall
          back to KNN-first + Python post-filter: fetch a larger candidate
          window via semantic search with no pre-filter, then discard any
          chunks whose PMID is not in ``allowed_pmids``.  This trades a small
          risk of returning fewer than ``size`` results for the ability to
          handle arbitrarily large scoped sets.

        Args:
            query_text: Raw text query for lexical (BM25) search.
            query_embedding: 3072-dim embedding vector for semantic search.
            allowed_pmids: PMID filter list (see strategy above).  Pass
                ``None`` to search the full tenant index; pass ``[]`` to
                return empty immediately; pass a list to restrict results.
            size: Maximum number of result chunks to return.
            since_date: Optional ISO-8601 date string (e.g. ``"2025-01-01"``).
                When provided, restricts results to chunks whose
                ``publication_date`` is on or after this date.

        Returns:
            List of matching chunks with fields: pmid, title, text, content_type,
            page_number, publication_url, pmc_url, doi_url, authors,
            publication_date, score.
        """
        if allowed_pmids is not None and len(allowed_pmids) == 0:
            logger.debug(
                "search_pubmed_articles: empty allowed_pmids — returning empty"
            )
            return []

        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return []

        pubmed_index = f"{_index_prefix()}-pubmed-articles-v1"

        # When allowed_pmids is None we search the full index — no pre-filter,
        # no post-filter.  The KNN k is sized to `size * 3` (same as the
        # pre-filter path) since we're not oversampling for a post-filter pass.
        if allowed_pmids is None:
            use_pre_filter = False
            allowed_set = None
            fetch_size = size * 3
        else:
            use_pre_filter = len(allowed_pmids) <= self._TERMS_FILTER_LIMIT
            allowed_set = set(allowed_pmids) if not use_pre_filter else None
            # When post-filtering we oversample so the filtered window still
            # contains enough unique (pmid, page) pairs to fill `size` results.
            fetch_size = (
                size * 3
                if use_pre_filter
                else max(size * self._KNN_OVERSAMPLE_FACTOR, 100)
            )

        try:
            bool_query: dict = {
                "should": [
                    {"match": {"text": {"query": query_text, "boost": 0.1}}},
                    {
                        "knn": {
                            "embedding": {
                                "vector": query_embedding,
                                "k": fetch_size,
                                "boost": 0.9,
                            }
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
            if use_pre_filter and allowed_pmids is not None:
                bool_query["filter"] = [{"terms": {"pmid": allowed_pmids}}]
            if since_date:
                # Append to existing filter list or create it; never clobbers
                # the PMID terms filter — both constraints must be satisfied.
                bool_query.setdefault("filter", []).append(
                    {"range": {"publication_date": {"gte": since_date}}}
                )

            search_body = {
                "size": fetch_size,
                "query": {"bool": bool_query},
                "_source": {"excludes": ["embedding"]},
            }

            response = client.search(index=pubmed_index, body=search_body)
            hits = response.get("hits", {}).get("hits", [])

            logger.debug(
                "search_pubmed_articles: %d raw hits (pre_filter=%s, pmid_filter=%s, requested=%d)",
                len(hits),
                use_pre_filter,
                "none" if allowed_pmids is None else len(allowed_pmids),
                size,
            )

            results = []
            seen = set()
            top_score: float | None = None
            for hit in hits:
                if len(results) >= size:
                    break
                source = hit.get("_source", {})
                pmid = source.get("pmid")
                # Post-filter: skip chunks not in the allowed set
                if allowed_set is not None and pmid not in allowed_set:
                    continue
                unique_key = (pmid, source.get("page_number"))
                if unique_key in seen:
                    continue

                hit_score = hit.get("_score", 0)
                # Track the highest score seen so far and drop results that fall
                # below 35% of it.  This prevents flooding the LLM context with
                # low-relevance chunks when the index is large and diverse.
                # Exception: when the caller scopes to a small explicit PMID list
                # (≤ 10 papers) every retrieved chunk is intentional, so we skip
                # the threshold to avoid silently dropping pages for those papers.
                is_exact_pmid_scope = (
                    allowed_pmids is not None and len(allowed_pmids) <= 10
                )
                if top_score is None:
                    top_score = hit_score
                elif (
                    not is_exact_pmid_scope
                    and top_score > 0
                    and hit_score < top_score * 0.35
                ):
                    break

                seen.add(unique_key)
                results.append(
                    {
                        "score": hit_score,
                        "pmid": pmid,
                        "title": source.get("title"),
                        "text": source.get("text"),
                        "content_type": source.get("content_type"),
                        "page_number": source.get("page_number"),
                        "publication_url": source.get("publication_url"),
                        "pmc_url": source.get("pmc_url"),
                        "doi_url": source.get("doi_url"),
                        "authors": source.get("authors"),
                        "publication_date": source.get("publication_date"),
                        "pdf_s3_key": source.get("pdf_s3_key"),
                    }
                )

            return results

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                "OpenSearch connection issue in search_pubmed_articles: %s",
                str(e)[:100],
                extra={"error_type": type(e).__name__},
            )
            return []
        except Exception as e:
            logger.error(
                "Failed to search pubmed articles: %s",
                e,
                extra={"error": str(e)},
                exc_info=False,
            )
            return []

    def get_all_unique_documents(
        self, persona: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get all unique documents from the unstructured-documents index.
        Groups documents by doc_id to return unique document metadata.

        Returns:
            List of unique documents with metadata (doc_id, title, file_name, is_internal, is_prc_approved, brand)
        """
        client = get_opensearch_client().get_client()
        if not client:
            logger.warning("OpenSearch client not available")
            return []

        try:
            unstructured_index = f"{_index_prefix()}-unstructured-documents-v3"
            normalized_persona = (persona or "tam").strip().lower()

            # Use composite aggregation with pagination to get all unique doc_ids without size limit
            # This ensures we fetch all unique documents regardless of count
            unique_docs = []
            after_key = None
            batch_size = 1000  # Fetch in batches for efficiency

            while True:
                search_body = {
                    "size": 0,  # Don't return documents, only aggregations
                    "query": {"term": {"personas": normalized_persona}}
                    if normalized_persona
                    else {"match_all": {}},
                    "aggs": {
                        "unique_docs": {
                            "composite": {
                                "size": batch_size,
                                "sources": [
                                    {"doc_id": {"terms": {"field": "doc_id.keyword"}}}
                                ],
                                **({"after": after_key} if after_key else {}),
                            },
                            "aggs": {
                                "sample_doc": {
                                    "top_hits": {
                                        "size": 1,
                                        "_source": {
                                            "includes": [
                                                "doc_id",
                                                "title",
                                                "file_name",
                                                "is_internal",
                                                "is_prc_approved",
                                                "brand",
                                                "personas",
                                            ]
                                        },
                                    }
                                }
                            },
                        }
                    },
                }

                response = client.search(index=unstructured_index, body=search_body)

                # Extract unique documents from aggregation results
                aggregations = response.get("aggregations", {})
                unique_docs_agg = aggregations.get("unique_docs", {})
                buckets = unique_docs_agg.get("buckets", [])

                for bucket in buckets:
                    hits = bucket.get("sample_doc", {}).get("hits", {}).get("hits", [])
                    if hits:
                        source = hits[0].get("_source", {})
                        unique_docs.append(
                            {
                                "doc_id": source.get("doc_id"),
                                "title": source.get("title", ""),
                                "file_name": source.get("file_name", ""),
                                "is_internal": source.get("is_internal", False),
                                "is_prc_approved": source.get("is_prc_approved", False),
                                "brand": source.get("brand"),
                                "personas": source.get("personas"),
                            }
                        )

                # Check if there are more results to fetch
                after_key = unique_docs_agg.get("after_key")
                if not after_key:
                    break

            logger.debug(f"Found {len(unique_docs)} unique documents from OpenSearch")
            return unique_docs

        except (
            ConnectionError,
            TimeoutError,
            OSError,
            OSConnectionError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.MaxRetryError,
            urllib3.exceptions.ConnectionError,
            urllib3.exceptions.HTTPError,
            urllib3.exceptions.ReadTimeoutError,
            BrokenPipeError,
            ConnectionResetError,
        ) as e:
            logger.warning(
                f"OpenSearch connection issue while getting unique documents: {str(e)[:100]}...",
                extra={
                    "error_type": type(e).__name__,
                },
            )
            return []
        except Exception as e:
            logger.error(
                f"Failed to get unique documents from OpenSearch: {e}",
                extra={"error": str(e)},
                exc_info=False,
            )
            return []

    def get_publication_pdf_s3_key_by_pmid(self, pmid: str) -> Optional[str]:
        """
        Fetch the tenant S3 key for the full PDF of a publication.

        pdf_s3_key points to data/pubmed/processed/{pmid}/pdf/{pmid}.pdf in the
        tenant S3 bucket.  It is excluded from search results so the LLM/agent
        never sees it, but is stored in OpenSearch so the presigned-url endpoint
        can generate a private S3 presigned URL for the frontend PDF viewer.

        Args:
            pmid: PubMed article ID

        Returns:
            S3 key string if found, None otherwise.
        """
        pubmed_index = f"{_index_prefix()}-pubmed-articles-v1"
        return self._get_single_source_field(
            index=pubmed_index,
            term_field="pmid",
            term_value=pmid,
            source_field="pdf_s3_key",
            extra_filters=[{"exists": {"field": "pdf_s3_key"}}],
        )


@cache
def get_search() -> OpenSearchCRUD:
    """The shared instance (was the module-level ``opensearch_crud``)."""
    return OpenSearchCRUD()
