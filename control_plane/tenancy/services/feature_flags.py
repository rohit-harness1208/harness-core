"""DB-backed feature flags for the deployment's tenant.

Flags are ``tenant_settings`` rows evaluated by ``domain.feature_flags``.
Which source wins (unchanged from the old code; ``client_settings`` applies
the first three):

- A flag resolved explicitly from its own ``tenant_settings`` row is
  authoritative: its True/False replaces anything else for that key.
- ``app_settings.feature_flags`` is the baseline the apps receive.
- For the listed per-user flags, each enabled row's ``config`` is OR-merged
  over the baseline: a row can only turn keys on, never off.
- PostHog (with ``FF_<KEY>`` overrides) is consulted only by
  ``is_crm_v2_enabled`` / ``is_crm_v2_enabled_for_tenant`` (the
  ``crm_v2_<tenant>`` fallback) and by direct ``PostHogFlags.is_enabled``
  calls. A TA-scoped ``crm_v2_<tenant>`` row is never overridden by
  PostHog or an admin role.

Everything else fails closed: a missing row, a lookup error or a targeting
miss is off. The S2S pipeline rows are cached for 30 seconds (5 after a
lookup error).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from libs.logging.logging import get_logger

from control_plane.tenancy.domain.feature_flags import (
    S2S_CALL_TYPES,
    crm_v2_flag_key,
    evaluate_flag_config_for_identities,
    evaluate_flag_config_from_record,
    hcp_hco_preselection_flag_key,
    is_ta_scoped,
    normalize_s2s_record,
    s2s_flag_key,
)
from control_plane.tenancy.domain.user_attributes import UserAttributeSource
from control_plane.tenancy.services.posthog_flags import PostHogFlags
from control_plane.tenancy.services.tenant_settings import TenantSettingsService

logger = get_logger(__name__)

S2S_FLAG_TTL_SECONDS = 30.0
S2S_FLAG_ERROR_TTL_SECONDS = 5.0
# S2S flag key -> (expires_at, normalised record or None); shared by the process.
_s2s_record_cache: dict[str, tuple[float, dict[str, Any] | None]] = {}


def clear_s2s_cache() -> None:
    """Forget cached S2S rows (for tests)."""
    _s2s_record_cache.clear()


class FlagLookupError(Exception):
    """A flag's eligibility could not be checked; callers must not read it as off."""


class FeatureFlagService:
    def __init__(
        self,
        settings: TenantSettingsService,
        *,
        attributes: UserAttributeSource,
        posthog: PostHogFlags,
    ) -> None:
        self._settings = settings
        self._attributes = attributes
        self._posthog = posthog

    @property
    def tenant_key(self) -> str:
        """The tenant every flag row is read under."""
        return self._settings.tenant

    def evaluate(
        self, record: dict[str, Any] | None, user_id: str
    ) -> dict[str, Any] | None:
        """An already-fetched record for one user id (no DB)."""
        return evaluate_flag_config_from_record(
            record, user_id, self.tenant_key, source=self._attributes
        )

    def evaluate_for_identities(
        self, record: dict[str, Any] | None, identities: Sequence[str | None]
    ) -> dict[str, Any] | None:
        """An already-fetched record for several identities of one caller (no DB)."""
        return evaluate_flag_config_for_identities(
            record, identities, self.tenant_key, source=self._attributes
        )

    async def get_config(self, feature_key: str, user_id: str) -> dict[str, Any] | None:
        """The flag's config if it is on for ``user_id``; ``None`` on any error."""
        try:
            record = await self._settings.get_setting(feature_key)
            return self.evaluate(record, user_id)
        except Exception as e:
            logger.error(
                f"Error fetching config for tenant feature flag '{feature_key}' "
                f"for user '{user_id}' in tenant '{self.tenant_key}': {e}"
            )
            return None

    async def is_enabled(self, feature_key: str, user_id: str) -> bool:
        """Whether the flag is on for ``user_id``; False on any error."""
        try:
            record = await self._settings.get_setting(feature_key)
            if not record:
                logger.debug(
                    f"No tenant feature flag '{feature_key}' found for "
                    f"tenant '{self.tenant_key}'"
                )
                return False
            return self.evaluate(record, user_id) is not None
        except Exception as e:
            logger.error(
                f"Error checking tenant feature flag '{feature_key}' "
                f"for user '{user_id}' in tenant '{self.tenant_key}': {e}"
            )
            return False

    async def get_config_for_identities(
        self, feature_key: str, identities: Sequence[str | None]
    ) -> dict[str, Any] | None:
        """One read of the flag, evaluated for every identity; ``None`` on error."""
        try:
            record = await self._settings.get_setting(feature_key)
            return self.evaluate_for_identities(record, identities)
        except Exception as e:
            logger.error(
                f"Error evaluating tenant feature flag '{feature_key}' "
                f"in tenant '{self.tenant_key}': {e}"
            )
            return None

    async def is_crm_v2_enabled(
        self,
        email: str,
        *,
        is_admin: bool = False,
        provider_user_id: str | None = None,
        raise_on_error: bool = False,
    ) -> bool:
        """CRM v2 access from the ``crm_v2_<tenant>`` row.

        A TA- or persona_ta-scoped row decides alone, from the user's
        attributes (looked up by ``provider_user_id``, else ``email``). Other
        rows let admins in, then the user's targeting, then PostHog. A lookup
        error falls back to PostHog, or raises ``FlagLookupError`` with
        ``raise_on_error``.
        """
        flag = crm_v2_flag_key(self.tenant_key)
        try:
            record = await self._settings.get_setting(flag)
            if is_ta_scoped(record):
                if record.get("status") != "enabled":
                    return False
                identity = provider_user_id or email
                if not identity:
                    return False
                attributes = (
                    await asyncio.to_thread(
                        self._attributes.get_user_data, self.tenant_key, identity
                    )
                    or {}
                )
                # Provider ids can be short unix ids, not emails: look up once
                # by id, then check email and attributes on their own.
                return (
                    evaluate_flag_config_from_record(
                        record,
                        attributes.get("email") or email,
                        self.tenant_key,
                        attributes=attributes,
                    )
                    is not None
                )
            if is_admin:
                return True
            if await asyncio.to_thread(self.evaluate, record, email) is not None:
                return True
        except Exception as e:
            logger.warning(f"[feature_flag] CRM v2 access lookup failed: {e}")
            if raise_on_error:
                raise FlagLookupError(
                    "CRM availability could not be checked. Please retry."
                ) from e
        return self._posthog.is_enabled(flag, email)

    async def is_crm_v2_enabled_for_tenant(self) -> bool:
        """Whether the ``crm_v2_<tenant>`` row is enabled, ignoring targeting.

        For admins, who have no persona mapping: they skip the row's
        conditions but not the row. Falls back to PostHog tenant-wide.
        """
        flag = crm_v2_flag_key(self.tenant_key)
        try:
            record = await self._settings.get_setting(flag)
            if record and record.get("status") == "enabled":
                return True
        except Exception:
            pass  # DB unavailable: fall through to PostHog.
        return self._posthog.is_enabled(flag, "")

    async def is_hcp_hco_preselection_enabled(self, user_id: str) -> bool:
        """The ``hcp_hco_preselection_<tenant>`` row for ``user_id``; no PostHog."""
        return await self.is_enabled(
            hcp_hco_preselection_flag_key(self.tenant_key), user_id
        )

    def _s2s_record(self, call_type: str) -> dict[str, Any] | None:
        if call_type not in S2S_CALL_TYPES:
            return None
        flag = s2s_flag_key(self.tenant_key, call_type)
        now = time.monotonic()
        cached = _s2s_record_cache.get(flag)
        if cached and now < cached[0]:
            return cached[1]
        try:
            record = self._settings.get_setting_sync(flag)
        except Exception as e:
            logger.warning(f"[feature_flag] {flag} lookup failed, S2S off: {e}")
            _s2s_record_cache[flag] = (now + S2S_FLAG_ERROR_TTL_SECONDS, None)
            return None
        record = normalize_s2s_record(record, flag)
        _s2s_record_cache[flag] = (now + S2S_FLAG_TTL_SECONDS, record)
        return record

    def get_s2s_pipeline_config(
        self, email: str | None, call_type: str = "pre_call"
    ) -> dict[str, Any] | None:
        """S2S options (``pipeline``, ``transcriber_model``) or None for classic.

        Reads the ``s2s_pipeline_<call_type>_<tenant>`` row. Missing rows,
        explicit off, targeting misses and errors are off. No PostHog.
        """
        try:
            return self.evaluate(self._s2s_record(call_type), (email or "").strip())
        except Exception:
            logger.warning(
                "[feature_flag] S2S evaluation failed tenant=%s call_type=%s, S2S off",
                self.tenant_key,
                call_type,
            )
            return None
