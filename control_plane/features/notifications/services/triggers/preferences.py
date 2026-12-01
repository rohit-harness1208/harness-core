"""Copied from ``processors/notification_trigger_processors/preferences.py``; unchanged apart from imports."""

from __future__ import annotations

from typing import Any

from libs.data_models.feature_flag.feature_flag_models import FEATURE_FLAG_KEYS
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class TriggerPreferenceProvider:
    """Hook point for scheduled notification rollout and future user preferences."""

    async def is_enabled(
        self,
        user_id: str,
        preference_key: str | None,
        user_email: str | None,
        user_properties: dict[str, Any] | None = None,
    ) -> bool:
        if not user_id:
            return False
        if not user_email:
            logger.info(
                "Scheduled notifications disabled for user_id=%s: missing email_id",
                user_id,
            )
            return False

        properties = {"email": user_email, **(user_properties or {})}

        try:
            from control_plane.tenancy import session_flags

            is_enabled = session_flags.check_feature_enabled(
                FEATURE_FLAG_KEYS.SCHEDULED_NOTIFICATIONS_ENABLED.value,
                user_email,
                user_properties=properties,
            )
            logger.debug(
                "Scheduled notifications feature flag for user_id=%s preference_key=%s enabled=%s",
                user_id,
                preference_key,
                is_enabled,
            )
            return bool(is_enabled)
        except Exception as exc:
            logger.error(
                "Failed to evaluate scheduled notifications feature flag for user_id=%s email=%s: %s",
                user_id,
                user_email,
                exc,
            )
            return False
