"""PostHog feature flags, with ``FF_<KEY>`` overrides that win over PostHog.

An override (from ``FeatureFlagSettings.overrides``, read once with the
settings) lets developers and CI flip a flag without the PostHog dashboard.
The PostHog client is built on the first flag that needs it; without
``POSTHOG_API_KEY`` that first use raises ``ValueError``.
"""

from __future__ import annotations

from typing import Any

import posthog
from libs.logging.logging import get_logger

from control_plane.config import FeatureFlagSettings

logger = get_logger(__name__)


class PostHogFlags:
    def __init__(self, settings: FeatureFlagSettings) -> None:
        self._settings = settings
        self._client: posthog.Posthog | None = None

    def _posthog(self) -> posthog.Posthog:
        if self._client is None:
            if self._settings.posthog_api_key is None:
                raise ValueError("POSTHOG_API_KEY environment variable is required")
            self._client = posthog.Posthog(
                self._settings.posthog_api_key.get_secret_value(),
                host=self._settings.posthog_host,
            )
        return self._client

    def is_enabled(
        self,
        key: str,
        user_email: str,
        user_properties: dict[str, Any] | None = None,
    ) -> bool:
        """The ``FF_<KEY>`` override if set, else PostHog's answer (False on error)."""
        override = self._settings.overrides.get(key.upper())
        if override is not None:
            logger.info(
                f"Feature flag '{key}' overridden by FF_{key.upper()} → {override}"
            )
            return override

        client = self._posthog()
        try:
            return client.feature_enabled(
                key=key,
                distinct_id=user_email,
                person_properties=user_properties or {},
            )
        except Exception as e:
            logger.error(
                f"Error checking feature flag '{key}' for user '{user_email}': {e}"
            )
            return False
