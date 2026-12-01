"""OpenSearch: session search index, documents, Darwin and PubMed search.

One vendor, so no base class or registry entry. Off when ``OPENSEARCH_ENDPOINT``
is unset (deployments without OpenSearch, e.g. Postgres session search).
"""

from control_plane.connectors.search.crud import OpenSearchCRUD, get_search
from control_plane.connectors.search.opensearch import (
    OpenSearchClient,
    get_opensearch_client,
    is_opensearch_enabled,
)

__all__ = [
    "OpenSearchCRUD",
    "OpenSearchClient",
    "get_opensearch_client",
    "get_search",
    "is_opensearch_enabled",
]
