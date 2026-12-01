"""Feature flags read under the tenant a caller names (the session's, a rep's).

``FeatureFlagService`` reads the deployment's tenant. These old
``libs.feature_flagging`` calls took the tenant from their caller instead, and
read its rows under that exact string; the flag conditions looked the user up
in that tenant's user directory. Same evaluation (``FeatureFlagService``), with
the caller's tenant:

- ``crm_v2_<tenant>`` and ``hcp_hco_preselection_<tenant>`` rows: the tenant
  as given (the old code did not normalise it).
- ``s2s_pipeline_<call_type>_<tenant>`` rows: stripped and lowercased, a blank
  tenant is off (as the old ``get_s2s_pipeline_config``).
- Persona / TA conditions ask ``client_user_directory(tenant)`` on each lookup;
  any error there is a miss, as the old seeder lookup's.
- A CRM v2 lookup error with ``raise_on_error`` raises ``FlagLookupError``
  (the api answers it with the old 503).

Copied behaviour from ``libs/feature_flagging/feature_flagging.py``
(``is_crm_v2_enabled``, ``is_hcp_hco_preselection_enabled``,
``get_s2s_pipeline_config``, ``check_feature_enabled``).
"""

from __future__ import annotations

from functools import cache
from typing import Any

from control_plane.config import get_settings
from control_plane.database import engine
from control_plane.tenancy.domain.feature_flags import normalize_tenant
from control_plane.tenancy.repositories.tenant_settings import (
    TenantSettingsRepository,
)
from control_plane.tenancy.services.extensions import client_user_directory
from control_plane.tenancy.services.feature_flags import FeatureFlagService
from control_plane.tenancy.services.posthog_flags import PostHogFlags


class _TenantRows:
    """``tenant_settings`` rows read under one tenant string, as given."""

    def __init__(self, tenant: str) -> None:
        self.tenant = tenant

    def get_setting_sync(self, setting_key: str) -> dict[str, Any] | None:
        with engine.transaction() as session:
            return TenantSettingsRepository(session).get(self.tenant, setting_key)

    async def get_setting(self, setting_key: str) -> dict[str, Any] | None:
        async with engine.async_transaction() as session:
            return await TenantSettingsRepository(session).get_async(
                self.tenant, setting_key
            )


class _TenantUsers:
    """The tenant's user directory, asked on each lookup (as the old code
    called the seeder getter each time)."""

    def __init__(self, tenant: str) -> None:
        self.tenant = tenant

    def get_user_data(self, tenant: str, user_id: str) -> dict[str, Any] | None:
        return client_user_directory(self.tenant).get_user_data(tenant, user_id)


@cache
def _posthog() -> PostHogFlags:
    return PostHogFlags(get_settings().feature_flags)


def flags_for(tenant: str) -> FeatureFlagService:
    """The flag service for rows read under ``tenant`` exactly as given."""
    return FeatureFlagService(
        _TenantRows(tenant), attributes=_TenantUsers(tenant), posthog=_posthog()
    )


async def is_crm_v2_enabled(
    tenant: str,
    email: str,
    *,
    is_admin: bool = False,
    provider_user_id: str | None = None,
    raise_on_error: bool = False,
) -> bool:
    return await flags_for(tenant).is_crm_v2_enabled(
        email,
        is_admin=is_admin,
        provider_user_id=provider_user_id,
        raise_on_error=raise_on_error,
    )


async def is_hcp_hco_preselection_enabled(tenant: str, user_id: str) -> bool:
    return await flags_for(tenant).is_hcp_hco_preselection_enabled(user_id)


def get_s2s_pipeline_config(
    tenant: str | None, email: str | None, call_type: str = "pre_call"
) -> dict[str, Any] | None:
    tenant = normalize_tenant(tenant)
    if not tenant:
        return None
    return flags_for(tenant).get_s2s_pipeline_config(email, call_type)


def check_feature_enabled(
    feature_key: str,
    user_identifier: str,
    user_properties: dict[str, Any] | None = None,
) -> bool:
    """A PostHog flag (``FF_<KEY>`` override first), as the old function."""
    return _posthog().is_enabled(feature_key, user_identifier, user_properties)


__all__ = [
    "check_feature_enabled",
    "flags_for",
    "get_s2s_pipeline_config",
    "is_crm_v2_enabled",
    "is_hcp_hco_preselection_enabled",
]
