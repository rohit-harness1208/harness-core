"""Read the ``tenant_settings`` table.

One row per (tenant_name, setting_key) holding a JSON value. ``app_settings``
is the settings JSON the apps load (theme, feature flags, menu); ``aad_config``
maps Azure AD groups to roles; most other keys are feature-flag records.
``tenant_name`` is matched exactly, so callers pass the canonical name.

Sync methods need a ``Session`` and the ``*_async`` ones an ``AsyncSession``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import Select, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from control_plane.database.models.tenancy import TenantSetting
from control_plane.tenancy.domain.server_only_settings import (
    SERVER_ONLY_SETTING_KEYS,
)

APP_SETTINGS_KEY = "app_settings"
AAD_CONFIG_KEY = "aad_config"


def setting_query(tenant_name: str, setting_key: str) -> Select:
    return select(TenantSetting).where(
        TenantSetting.tenant_name == tenant_name,
        TenantSetting.setting_key == setting_key,
    )


def settings_query(tenant_name: str, setting_keys: list[str]) -> Select:
    return select(TenantSetting).where(
        TenantSetting.tenant_name == tenant_name,
        TenantSetting.setting_key.in_(setting_keys),
    )


def client_visible_keys(setting_keys: Iterable[str]) -> list[str]:
    """``setting_keys`` once each, in order, without server-only keys."""
    return [k for k in dict.fromkeys(setting_keys) if k not in SERVER_ONLY_SETTING_KEYS]


class TenantSettingsRepository:
    def __init__(self, session: Session | AsyncSession) -> None:
        self._session = session

    def get(self, tenant_name: str, setting_key: str) -> dict[str, Any] | None:
        """The setting's JSON value, or ``None``."""
        row = (
            self._session.execute(setting_query(tenant_name, setting_key).limit(1))
            .scalars()
            .first()
        )
        return row.setting_value if row else None

    def get_app_settings(self, tenant_name: str) -> dict[str, Any] | None:
        return self.get(tenant_name, APP_SETTINGS_KEY)

    def get_aad_config(self, tenant_name: str) -> dict[str, Any] | None:
        """``{"group_role_map": {...}, "role_priority": [...]}``, or ``None``."""
        return self.get(tenant_name, AAD_CONFIG_KEY)

    async def get_async(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None:
        result = await self._session.execute(setting_query(tenant_name, setting_key))
        row = result.scalar_one_or_none()
        return row.setting_value if row else None

    async def get_many_async(
        self, tenant_name: str, setting_keys: list[str]
    ) -> dict[str, dict[str, Any]]:
        """``{setting_key: value}`` for the keys that exist, in one query.

        Server-only keys are never read, so they cannot reach a client.
        """
        keys = client_visible_keys(setting_keys)
        if not keys:
            return {}
        result = await self._session.execute(settings_query(tenant_name, keys))
        return {row.setting_key: row.setting_value for row in result.scalars().all()}

    def get_value_text(self, tenant_name: str, setting_key: str) -> Any:
        """The setting's value through the raw query user management's
        ``get_user_management_labels`` ran (``scalar_one_or_none``)."""
        return self._session.execute(
            text(
                "SELECT setting_value FROM tenant_settings "
                "WHERE tenant_name = :tn AND setting_key = :sk"
            ),
            {"tn": tenant_name, "sk": setting_key},
        ).scalar_one_or_none()
