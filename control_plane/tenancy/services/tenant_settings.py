"""The tenant's ``tenant_settings`` rows: app settings, single settings, AAD config.

Every read is for the deployment's data tenant (``context.data_tenant``),
except the two ``*_for_tenant`` reads auth uses, and opens its own short
transaction. Pass other ``transaction``/``async_transaction`` factories to
read from somewhere else (tests).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any

from control_plane.database import engine
from control_plane.tenancy.domain.tenant_context import TenantContext
from control_plane.tenancy.repositories.tenant_settings import (
    TenantSettingsRepository,
)


class TenantSettingsService:
    def __init__(
        self,
        context: TenantContext,
        *,
        transaction: Callable[[], AbstractContextManager[Any]] | None = None,
        async_transaction: Callable[[], AbstractAsyncContextManager[Any]] | None = None,
    ) -> None:
        self.context = context
        self._transaction = transaction or engine.transaction
        self._async_transaction = async_transaction or engine.async_transaction

    @property
    def tenant(self) -> str:
        return self.context.data_tenant

    def get_app_settings(self) -> dict[str, Any] | None:
        """The ``app_settings`` JSON with the client's persona prompts merged in.

        ``None`` when the tenant has no app settings. Client prompts win over
        same-persona prompts stored in the row; the row is not changed.
        """
        with self._transaction() as session:
            raw = TenantSettingsRepository(session).get_app_settings(self.tenant)
        if not raw:
            return None
        config_prompts = {
            persona: list(prompts)
            for persona, prompts in self.context.config.persona_prompts.items()
        }
        if not config_prompts:
            return raw
        settings = {**raw}
        existing = settings.get("persona_prompts")
        if not isinstance(existing, dict):
            existing = {}
        settings["persona_prompts"] = {**existing, **config_prompts}
        return settings

    def get_setting_sync(self, setting_key: str) -> dict[str, Any] | None:
        with self._transaction() as session:
            return TenantSettingsRepository(session).get(self.tenant, setting_key)

    async def get_setting(self, setting_key: str) -> dict[str, Any] | None:
        async with self._async_transaction() as session:
            return await TenantSettingsRepository(session).get_async(
                self.tenant, setting_key
            )

    # The two reads below name the tenant themselves. Only auth uses them, for
    # checks that read another tenant's row exactly as the old code did: the
    # partner key (tenant from the request URL) and the admin gate and access
    # password (tenant from ``TENANT_NAME`` or the caller's token).

    def get_setting_for_tenant_sync(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None:
        with self._transaction() as session:
            return TenantSettingsRepository(session).get(tenant_name, setting_key)

    async def get_setting_for_tenant(
        self, tenant_name: str, setting_key: str
    ) -> dict[str, Any] | None:
        async with self._async_transaction() as session:
            return await TenantSettingsRepository(session).get_async(
                tenant_name, setting_key
            )

    async def get_settings(self, setting_keys: list[str]) -> dict[str, dict[str, Any]]:
        """``{key: value}`` for the keys that exist, in one query; never server-only keys."""
        async with self._async_transaction() as session:
            return await TenantSettingsRepository(session).get_many_async(
                self.tenant, setting_keys
            )

    def get_aad_config(self) -> dict[str, Any] | None:
        """``{"group_role_map": {...}, "role_priority": [...]}``, or ``None``."""
        with self._transaction() as session:
            return TenantSettingsRepository(session).get_aad_config(self.tenant)
