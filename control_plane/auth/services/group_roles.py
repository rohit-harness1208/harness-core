"""Which role an Azure AD user gets from their groups.

Copied from ``libs.commons.auth.aad.resolve_role_from_groups``. The group map
comes from the tenant's ``aad_config`` setting, else from settings
(``AAD_GROUP_ROLE_MAP`` / ``AAD_ROLE_PRIORITY``); Microsoft Graph says which
mapped groups the user is in; the priority rule is ``domain.group_roles``.
"""

from __future__ import annotations

from typing import Protocol

from control_plane.auth.domain.group_roles import resolve_role
from control_plane.config import get_settings
from control_plane.connectors.identity.azure_ad import AzureAdConnector


class AadConfigSource(Protocol):
    """Tenancy's ``TenantSettingsService`` (only ``get_aad_config`` is used)."""

    def get_aad_config(self) -> dict | None: ...


class GroupRoleService:
    def __init__(
        self, azure: AzureAdConnector, tenant_settings: AadConfigSource
    ) -> None:
        self._azure = azure
        self._tenant_settings = tenant_settings

    async def resolve_role_from_groups(
        self, access_token: str, oid: str
    ) -> tuple[str | None, bool]:
        """Resolve the highest-priority role for a user based on AD group membership.

        Returns (resolved_role, group_gating_active) where:
          - resolved_role: matched role name, or None if user is not in any mapped group
          - group_gating_active: True when group gating is configured (even if no match)
        """
        # Sync database read, as before.
        aad_config = self._tenant_settings.get_aad_config()

        if aad_config:
            group_role_map: dict[str, str] = aad_config.get("group_role_map") or {}
            role_priority: list[str] = aad_config.get("role_priority") or []
        else:
            # Fall back to settings
            aad = get_settings().auth.aad
            if not aad.group_role_map:
                return None, False
            group_role_map = aad.group_role_map
            role_priority = list(aad.role_priority)

        if not group_role_map:
            return None, False

        all_group_ids = list(group_role_map.keys())
        matched_group_ids = await self._azure.check_member_groups(
            access_token, oid, all_group_ids
        )

        role = resolve_role(matched_group_ids, group_role_map, role_priority)
        return role, True
