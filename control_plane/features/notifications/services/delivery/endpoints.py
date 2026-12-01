"""
User Endpoint Service

Handles retrieval of user push notification endpoints (read from PG).

Copied from ``processors/notification_processors/user_endpoint_service.py``.
Changes: the user's preferences row (a conversations table) is read through
``Conversations.get_preferences`` (the same repository read; it logs and
returns None on a database error, which this service already treats as "no
endpoints").
"""

from typing import List

from libs.logging.logging import get_logger

from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


class UserEndpointService:
    """Service for managing user push notification endpoints."""

    async def get_user_push_endpoints(self, user_id: str) -> List[str]:
        """
        Get user's SNS push endpoints from user preferences (read from PG).
        """
        try:
            if not user_id:
                return []

            preferences = await Conversations().get_preferences(user_id)

            if not preferences:
                logger.debug(f"No preferences found for user {user_id}")
                return []

            # Extract SNS endpoints from preferences (same shape as DynamoDB Item)
            notifications = preferences.get("notifications") or {}
            push_config = notifications.get("push") or {}
            sns_endpoints = push_config.get("snsEndpoints") or []

            # Filter out None/empty endpoints
            valid_endpoints = [endpoint for endpoint in sns_endpoints if endpoint]

            if valid_endpoints:
                logger.info(
                    f"Found {len(valid_endpoints)} push endpoints for user {user_id}"
                )
                return valid_endpoints
            else:
                logger.info(f"No valid push endpoints found for user {user_id}")
                return []

        except Exception as e:
            logger.error(f"Error getting push endpoints for user {user_id}: {e}")
            return []
