"""The Metabase-embedded HQ dashboard: a signed iframe URL.

Copied from ``analytics/dashboard/dashboard_service.py``. Changes: the
Metabase site URL, secret and dashboard id come from Settings ``analytics.*``
(read raw, as the old ``os.getenv``), read when used instead of at import. The
unused ``S3_BUCKET_NAME`` module constant is dropped (nothing read it). The URL
is signed locally (no network call), so no connector.
"""

from datetime import datetime
from typing import Dict

import jwt
from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


class DashboardService:
    @staticmethod
    async def get_metabase_dashboard_url(
        dashboard_type: str, expiration_minutes: int = 10
    ) -> Dict[str, str]:
        """
        Generate a Metabase embedded dashboard URL with JWT token.

        Args:
            dashboard_id: ID of the Metabase dashboard (default: 2)
            expiration_minutes: Token expiration time in minutes (default: 10)

        Returns:
            Complete Metabase iframe URL with embedded token

        Raises:
            Exception: If JWT token generation fails
            :param expiration_minutes:
            :param dashboard_type:
        """
        analytics = get_settings().analytics
        dashboard_mapping = {
            "usage_analytics": analytics.metabase_dashboard_id,
        }
        try:
            # Create JWT payload
            payload = {
                "resource": {"dashboard": dashboard_mapping[dashboard_type]},
                "params": {},
                "exp": int((datetime.now().timestamp()))
                + (expiration_minutes * 60),  # expiration time
            }

            # Generate JWT token
            secret = analytics.metabase_secret_key
            token = jwt.encode(
                payload,
                secret.get_secret_value() if secret is not None else None,
                algorithm="HS256",
            )

            # Construct iframe URL
            iframe_url = (
                f"{analytics.metabase_site_url}/embed/dashboard/{token}"
                "#bordered=true&titled=true"
            )

            return {
                "dashboard_url": iframe_url,
            }

        except KeyError:
            # Re-raise KeyError so the route handler can catch it
            raise
        except Exception as e:
            logger.error(f"Error generating Metabase dashboard URL: {e}", exc_info=True)
            raise Exception(f"Error generating Metabase dashboard URL: {str(e)}")
