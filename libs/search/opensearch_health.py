from libs.logging.logging import get_logger
from libs.search.opensearch_client import opensearch_client

logger = get_logger(__name__)


class OpenSearchHealth:
    """OpenSearch health monitoring and diagnostics."""

    @staticmethod
    def ping() -> bool:
        """Simple ping test to check if OpenSearch is reachable."""
        return opensearch_client.ping()


# Global health instance
opensearch_health = OpenSearchHealth()
