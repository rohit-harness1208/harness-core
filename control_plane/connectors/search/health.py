# UNUSED: no callers on dev as of 2026-11-03; copied by the copy rule, review after
# the refactor.
"""OpenSearch ping (copied from ``libs/search/opensearch_health.py``)."""

from libs.logging.logging import get_logger

from control_plane.connectors.search.opensearch import get_opensearch_client

logger = get_logger(__name__)


class OpenSearchHealth:
    """OpenSearch health monitoring and diagnostics."""

    @staticmethod
    def ping() -> bool:
        """Simple ping test to check if OpenSearch is reachable."""
        return get_opensearch_client().ping()


# The old module built a global ``opensearch_health`` at import; nothing used it.
