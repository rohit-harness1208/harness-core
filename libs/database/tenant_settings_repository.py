"""
Tenant settings repository: read tenant settings from PostgreSQL (sync).

Uses tenant_settings table with setting_key='app_settings' for the full
settings JSON (theme, feature_flags, menu_options).

setting_key='aad_config' stores AAD group-role mapping:
  {"group_role_map": {"<group_id>": "<role>"}, "role_priority": ["role1", "role2"]}
"""

from typing import Any

from sqlalchemy import select

# Server-only keys (e.g. the access-password hash) never go to a client; the
# batched fetch below, which feeds /tenant/settings, drops them.
from libs.commons.server_only_settings import (  # noqa: F401
    ACCESS_PASSWORD_KEY,
    SERVER_ONLY_SETTING_KEYS,
)
from libs.database.sync_models import TenantSetting
from libs.database.sync_session import AsyncSessionLocal, SyncSessionLocal

APP_SETTINGS_KEY = "app_settings"
AAD_CONFIG_KEY = "aad_config"


def get_aad_config_by_tenant_name(tenant_name: str) -> dict[str, Any] | None:
    """Return aad_config for a tenant: {group_role_map: {...}, role_priority: [...]}, or None if not found."""
    session = SyncSessionLocal()
    try:
        row = (
            session.query(TenantSetting)
            .filter(
                TenantSetting.tenant_name == tenant_name,
                TenantSetting.setting_key == AAD_CONFIG_KEY,
            )
            .first()
        )
        if not row:
            return None
        return row.setting_value
    finally:
        session.close()


def get_tenant_setting_by_key(
    tenant_name: str, setting_key: str
) -> dict[str, Any] | None:
    """Sync: the setting_value JSON for a (tenant_name, setting_key), or None."""
    session = SyncSessionLocal()
    try:
        row = (
            session.query(TenantSetting)
            .filter(
                TenantSetting.tenant_name == tenant_name,
                TenantSetting.setting_key == setting_key,
            )
            .first()
        )
        return row.setting_value if row else None
    finally:
        session.close()


def get_app_settings_by_tenant_name(tenant_name: str) -> dict[str, Any] | None:
    """
    Return the app_settings JSON for a tenant by tenant_name, or None if not found.
    """
    session = SyncSessionLocal()
    try:
        row = (
            session.query(TenantSetting)
            .filter(
                TenantSetting.tenant_name == tenant_name,
                TenantSetting.setting_key == APP_SETTINGS_KEY,
            )
            .first()
        )
        if not row:
            return None
        return row.setting_value
    finally:
        session.close()


async def get_tenant_setting_async(
    tenant_name: str, setting_key: str
) -> dict[str, Any] | None:
    """
    Async: return the setting_value JSON for a specific (tenant_name, setting_key), or None.
    """
    async with AsyncSessionLocal() as session:
        q = select(TenantSetting).where(
            TenantSetting.tenant_name == tenant_name,
            TenantSetting.setting_key == setting_key,
        )
        result = await session.execute(q)
        row = result.scalar_one_or_none()
        return row.setting_value if row else None


async def get_tenant_settings_async(
    tenant_name: str, setting_keys: list[str]
) -> dict[str, dict[str, Any]]:
    """
    Async: fetch multiple tenant settings in a single query.

    Returns a ``{setting_key: setting_value}`` mapping for the requested
    *setting_keys* that exist for *tenant_name*. Keys with no matching row are
    simply absent from the result. Duplicate keys in *setting_keys* are
    de-duplicated so the underlying query only requests each key once.

    This is the batched counterpart to :func:`get_tenant_setting_async` and
    exists to avoid issuing one ``SELECT`` per key (an N+1 query pattern).
    """
    if not setting_keys:
        return {}

    unique_keys = [
        k for k in dict.fromkeys(setting_keys) if k not in SERVER_ONLY_SETTING_KEYS
    ]
    if not unique_keys:
        return {}

    async with AsyncSessionLocal() as session:
        q = select(TenantSetting).where(
            TenantSetting.tenant_name == tenant_name,
            TenantSetting.setting_key.in_(unique_keys),
        )
        result = await session.execute(q)
        rows = result.scalars().all()
        return {row.setting_key: row.setting_value for row in rows}
