"""User notification preferences and device registration.

Copied from ``user_preferences/services/user_preferences_service.py``. Changes:
repository calls go through ``PreferencesRepository`` in one transaction each
(module-level helpers keep the old aliases' names). The client's
notification channels come from its pack (``client_extensions(tenant)``, as the
old registry chose them; client packs step 1).
"""

import time
from typing import Any, Dict, Optional

from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.conversations.repositories.preferences import (
    PreferencesRepository,
)
from control_plane.tenancy import client_extensions

logger = get_logger(__name__)


def user_prefs_repo_get(user_id: str) -> dict | None:
    with transaction() as db:
        return PreferencesRepository(db).get_by_user_id(user_id)


def user_prefs_repo_list_push_enabled(limit: int = 100) -> list:
    with transaction() as db:
        return PreferencesRepository(db).list_users_with_push_enabled(limit=limit)


def user_prefs_repo_upsert_from_item(item: dict) -> bool:
    with transaction() as db:
        return PreferencesRepository(db).upsert_from_dynamodb_item(item)


class UserPreferencesService:
    """Service for managing user notification preferences and SNS endpoints."""

    async def update_notification_preferences(
        self,
        user_id: str,
        device_token: str,
        push_notification_enabled: bool,
        tenant_id: str = "",
    ) -> Dict[str, Any]:
        """
        Update user notification preferences.
        Device registration is delegated to the tenant-specific NotificationProvider.
        """
        try:
            sns_endpoint_arn = None
            if push_notification_enabled and device_token and tenant_id:
                try:
                    # Imported here: notifications' package imports this feature.
                    from control_plane.features.notifications.extension_points import (  # noqa: E501
                        NotificationChannels,
                    )

                    provider = client_extensions(tenant_id).get(NotificationChannels)
                    sns_endpoint_arn = await provider.register_device(
                        user_id, device_token
                    )
                except Exception as reg_err:
                    logger.warning(
                        "Device registration failed for user %s (tenant=%s): %s",
                        user_id,
                        tenant_id,
                        reg_err,
                    )

            # Prepare user preferences data
            preferences_data = {
                "userId": user_id,
                "notifications": {
                    "push": {
                        "deviceTokens": [device_token] if device_token else [],
                        "snsEndpoints": [sns_endpoint_arn] if sns_endpoint_arn else [],
                    }
                },
                "pushNotificationEnabled": push_notification_enabled,
                "updatedAt": int(time.time() * 1000),  # Current timestamp in ms
            }

            # Get existing preferences to preserve createdAt (read from PG only; DynamoDB fallback commented out)
            existing = user_prefs_repo_get(user_id)
            if existing and existing.get("createdAt") is not None:
                preferences_data["createdAt"] = existing["createdAt"]
            else:
                preferences_data["createdAt"] = preferences_data["updatedAt"]

            # self.table.put_item(Item=preferences_data)  # DynamoDB write - commented out; using Postgres only

            try:
                user_prefs_repo_upsert_from_item(preferences_data)
            except Exception as pg_err:
                logger.warning(
                    "PG user preferences upsert failed: %s",
                    pg_err,
                )

            logger.info(f"Updated notification preferences for user {user_id}")

            return {
                "success": True,
                "userId": user_id,
                "pushNotificationEnabled": push_notification_enabled,
                "snsEndpointArn": sns_endpoint_arn,
            }

        except Exception as e:
            logger.error(
                f"Error updating notification preferences for user {user_id}: {str(e)}"
            )
            raise

    async def get_user_preferences(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get user notification preferences (read from PG).
        """
        try:
            return user_prefs_repo_get(user_id)
        except Exception as e:
            logger.error(f"Error getting user preferences for {user_id}: {str(e)}")
            return None

    async def get_users_with_push_enabled(self, limit: int = 100) -> list:
        """
        Get users with push notifications enabled (read from PG).
        """
        try:
            return user_prefs_repo_list_push_enabled(limit=limit)
        except Exception as e:
            logger.error(f"Error listing users with push enabled: {str(e)}")
            return []
