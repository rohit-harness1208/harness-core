"""OpenSearch connection (AWS managed/serverless with IAM, or local).

Copied from ``libs/search/opensearch_client.py``. Changes: the endpoint and
region come from ``Settings`` (``search.endpoint``, ``aws.region``) instead of
env reads, and the shared client is built on first use
(``get_opensearch_client``) instead of at import.
"""

from functools import cache
from typing import Optional
from urllib.parse import urlparse

from boto3 import Session
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)

# Try to import OpenSearch and AWS auth with proper error handling
try:
    from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection
    from opensearchpy.exceptions import (
        ConnectionError as OSConnectionError,
    )
    from opensearchpy.exceptions import (
        NotFoundError,
    )

    OPENSEARCH_AVAILABLE = True
    AWS_AUTH_AVAILABLE = True
except ImportError as e:
    logger.warning(f"OpenSearch or AWS auth not available: {e}")
    OPENSEARCH_AVAILABLE = False
    AWS_AUTH_AVAILABLE = False

    # Create dummy classes to prevent import errors
    class OpenSearch:
        def __init__(self, *args, **kwargs):
            pass

    class RequestsHttpConnection:
        pass

    class NotFoundError(Exception):
        pass

    class OSConnectionError(Exception):
        pass

    class AWSV4SignerAuth:
        def __init__(self, *args, **kwargs):
            pass


# Sentinel the CDK/ECS task definitions use for unset optional env vars.
_UNSET_SENTINEL = "not-provided"


def _opensearch_endpoint() -> Optional[str]:
    """Read ``OPENSEARCH_ENDPOINT`` (Settings, raw), treating blanks and the
    infra ``not-provided`` sentinel as unset, as before."""
    endpoint = get_settings().search.endpoint
    if not endpoint or endpoint == _UNSET_SENTINEL:
        return None
    return endpoint


def is_opensearch_enabled() -> bool:
    """Return True only when an OpenSearch endpoint is configured (mirrors
    ``is_langfuse_enabled``).

    Deployments without OpenSearch leave ``OPENSEARCH_ENDPOINT`` blank or set to
    the infra sentinel. That is a supported configuration, not a failure, so
    callers should skip OpenSearch work quietly rather than reporting an error.
    """
    return _opensearch_endpoint() is not None


class OpenSearchClient:
    """AWS OpenSearch client with IAM authentication (supports both managed and serverless)."""

    def __init__(self):
        self.client: Optional[OpenSearch] = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize OpenSearch client (AWS or local)."""
        if not OPENSEARCH_AVAILABLE:
            logger.warning(
                "OpenSearch library not available, search functionality disabled"
            )
            return

        opensearch_endpoint = _opensearch_endpoint()

        if not opensearch_endpoint:
            logger.warning(
                "OPENSEARCH_ENDPOINT not configured, OpenSearch indexing disabled"
            )
            return

        use_aws = "amazonaws.com" in opensearch_endpoint

        try:
            if use_aws:
                if not AWS_AUTH_AVAILABLE:
                    logger.warning(
                        "AWS authentication not available, OpenSearch indexing disabled"
                    )
                    return
                self._initialize_aws_client(opensearch_endpoint)
            else:
                self._initialize_local_client(opensearch_endpoint)

        except (ConnectionError, TimeoutError, OSError) as e:
            logger.warning(
                f"OpenSearch connection issue during initialization: {str(e)[:100]}..."
            )
            self.client = None
        except Exception as e:
            logger.error(f"Failed to initialize OpenSearch client: {e}", exc_info=False)
            self.client = None

    def _initialize_aws_client(self, opensearch_endpoint: str):
        """Initialize AWS OpenSearch client with IAM authentication (managed or serverless)."""
        region = get_settings().aws.region

        url = urlparse(opensearch_endpoint)
        credentials = Session().get_credentials()

        if not credentials:
            logger.error("No AWS credentials available for OpenSearch authentication")
            return

        # Create AWSV4SignerAuth for IAM authentication
        # Auto-detect service type based on endpoint URL
        if "aoss." in opensearch_endpoint:
            service_name = "aoss"  # OpenSearch Serverless
            logger.debug("Detected OpenSearch Serverless endpoint")
        else:
            service_name = "es"  # Managed OpenSearch Service
            logger.debug("Detected managed OpenSearch Service endpoint")

        auth = AWSV4SignerAuth(credentials, region, service_name)

        # Reduce "connection reset by peer" when reusing idle connections closed by
        # NLB/AOSS: larger pool spreads reuse, more retries recover from stale socket.
        # For TCP keepalive (best fix in EKS), set at container/infra level, e.g.:
        #   sysctl -w net.ipv4.tcp_keepalive_time=60 (or pod securityContext).
        self.client = OpenSearch(
            hosts=[{"host": url.netloc, "port": url.port or 443}],
            http_auth=auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            http_compress=True,
            pool_maxsize=25,
            timeout=30,
            max_retries=5,
            retry_on_timeout=True,
            sniff_on_start=False,
            sniff_on_connection_fail=False,
        )
        logger.info(f"Initialized AWS OpenSearch client for {opensearch_endpoint}")

    def _initialize_local_client(self, opensearch_endpoint: str):
        """Initialize local OpenSearch client without authentication."""
        url = urlparse(opensearch_endpoint)

        # For local OpenSearch, use simple connection without AWS auth
        self.client = OpenSearch(
            hosts=[{"host": url.hostname or "localhost", "port": url.port or 9200}],
            http_auth=None,
            use_ssl=url.scheme == "https",
            verify_certs=False,  # For local dev, typically don't verify certs
            connection_class=RequestsHttpConnection,
            http_compress=True,
            pool_maxsize=25,
            timeout=30,
            max_retries=5,
            retry_on_timeout=True,
            sniff_on_start=False,
            sniff_on_connection_fail=False,
        )
        logger.info(f"Initialized local OpenSearch client for {opensearch_endpoint}")

    def get_client(self) -> Optional[OpenSearch]:
        """Get the OpenSearch client instance."""
        return self.client

    def is_available(self) -> bool:
        """Check if OpenSearch client is available and connected."""
        return self.client is not None

    def ping(self) -> bool:
        """Test the connection to OpenSearch."""
        if not self.client:
            return False
        try:
            return self.client.ping()
        except Exception as e:
            logger.error(f"OpenSearch ping failed: {e}")
            return False


@cache
def get_opensearch_client() -> OpenSearchClient:
    """The shared client (was the module-level ``opensearch_client``)."""
    return OpenSearchClient()
