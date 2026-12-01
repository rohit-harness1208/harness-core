"""From verified token claims to a ``User``: users-table lookups and provisioning.

Copied from ``libs.commons.auth.bearer_auth`` (``_user_from_cognito_bearer``
and ``_user_from_aad_bearer_async``, after their token checks) and
``authentication.services.acl_service`` (``AclService``).

Each old repository call opened, and for writes committed, its own database
session; here each one runs in its own ``async_transaction()``.

The Azure AD path (``user_from_aad_claims``) is ready but not wired: the
Azure token check is blocked (see ``token_verification``).
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

from libs.logging.logging import get_logger

from control_plane.auth.domain.acl_entry import AclEntry
from control_plane.auth.domain.tokens import user_from_cognito_claims
from control_plane.auth.domain.user import User
from control_plane.auth.repositories.users import UserRepository
from control_plane.auth.services.group_roles import GroupRoleService
from control_plane.config import get_settings
from control_plane.database import engine

logger = get_logger(__name__)

AsyncTransaction = Callable[[], AbstractAsyncContextManager[Any]]


def _acl_entry(d: dict[str, Any]) -> AclEntry:
    return AclEntry(
        id=d["id"],
        tenant_name=d["tenant_name"],
        email_id=d["email_id"],
        role=d["role"],
        status=d["status"],
        app_access_status=d.get("app_access_status") or d["status"],
        provider_user_id=d.get("provider_user_id"),
        persona=d.get("persona"),
    )


class AclService:
    """ACL lookups and updates on the users table; errors give None/False."""

    def __init__(self, *, async_transaction: AsyncTransaction | None = None) -> None:
        self._async_transaction = async_transaction or engine.async_transaction

    async def get_role_by_email(self, email: str) -> str | None:
        """Get user role by email. Returns role name if found (active preferred), None otherwise."""
        try:
            logger.debug(f"Looking up role for email: {email}")
            async with self._async_transaction() as session:
                role = await UserRepository(session).get_role_by_email_async(email)
            if role:
                logger.info(f"Found role '{role}' for email: {email}")
            else:
                logger.warning(f"No ACL entry found for email: {email}")
            return role
        except Exception as e:
            logger.error(
                f"Error fetching role for email {email}: {type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return None

    async def get_acl_entry_by_email(self, email: str) -> AclEntry | None:
        """Get full ACL entry by email. Returns first active entry if found, None otherwise."""
        try:
            logger.debug(f"Looking up ACL entry for email: {email}")
            async with self._async_transaction() as session:
                d = await UserRepository(session).get_by_email_async(email)
            if not d:
                logger.warning(f"No ACL entry found for email: {email}")
                return None
            logger.debug(
                f"Found ACL entry for {email}: role={d.get('role')}, "
                f"tenant_name={d.get('tenant_name')}, status={d.get('status')}"
            )
            return _acl_entry(d)
        except Exception as e:
            logger.error(
                f"Error fetching ACL entry for email {email}: {type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return None

    async def get_acl_entry_by_sub(self, sub: str) -> AclEntry | None:
        """Get ACL entry by auth_broker_sub (AAD sub / Cognito sub), with UUID fallback."""
        if not sub:
            return None
        try:
            async with self._async_transaction() as session:
                d = await UserRepository(session).get_by_sub_async(sub)
            if not d:
                return None
            logger.info(
                f"Found ACL entry by sub={sub}: role={d.get('role')}, "
                f"tenant_name={d.get('tenant_name')}, status={d.get('status')}"
            )
            return _acl_entry(d)
        except Exception as e:
            logger.error(f"Error fetching ACL entry for sub {sub}: {e}", exc_info=True)
            return None

    async def get_acl_entry_by_provider_user_id(
        self, provider_user_id: str
    ) -> AclEntry | None:
        """Get full ACL entry by provider_user_id. Returns first active entry if found, None otherwise."""
        if not provider_user_id:
            logger.debug("provider_user_id is None or empty, skipping lookup")
            return None
        try:
            logger.debug(
                f"Looking up ACL entry for provider_user_id: {provider_user_id}"
            )
            async with self._async_transaction() as session:
                d = await UserRepository(session).get_by_provider_user_id_async(
                    provider_user_id
                )
            if not d:
                logger.warning(
                    f"No ACL entry found for provider_user_id: {provider_user_id}"
                )
                return None
            logger.info(
                f"Found ACL entry for provider_user_id {provider_user_id}: "
                f"role={d.get('role')}, tenant_name={d.get('tenant_name')}, "
                f"status={d.get('status')}"
            )
            return _acl_entry(d)
        except Exception as e:
            logger.error(
                f"Error fetching ACL entry for provider_user_id {provider_user_id}: "
                f"{type(e).__name__}: {str(e)}",
                exc_info=True,
            )
            return None

    async def update_status(self, acl_id: str, status: str) -> bool:
        """Update user status by id (Postgres User.id). Returns True if successful."""
        try:
            async with self._async_transaction() as session:
                ok = await UserRepository(session).update_status_async(acl_id, status)
            if ok:
                logger.debug(f"Updated ACL entry {acl_id} status to '{status}'")
            return ok
        except Exception as e:
            logger.error(f"Error updating ACL entry {acl_id} status: {e}")
            return False


class ProvisioningService:
    def __init__(
        self,
        acl: AclService | None = None,
        *,
        group_roles: GroupRoleService | None = None,
        async_transaction: AsyncTransaction | None = None,
    ) -> None:
        self._async_transaction = async_transaction or engine.async_transaction
        self.acl = acl or AclService(async_transaction=self._async_transaction)
        self._group_roles = group_roles

    async def user_from_cognito_claims(self, claims: dict[str, Any]) -> User:
        """The user a verified Cognito access token describes.

        Role, tenant and access status missing from the token are filled from
        the users table: by provider user id, else by email.
        """
        user = user_from_cognito_claims(claims)
        if not user.role or not user.tenant_id or not user.app_access_status:
            try:
                acl_entry = (
                    await self.acl.get_acl_entry_by_provider_user_id(
                        user.provider_user_id
                    )
                    if user.provider_user_id
                    else None
                )
                if not acl_entry and user.email:
                    acl_entry = await self.acl.get_acl_entry_by_email(user.email)

                if acl_entry:
                    user.role = user.role or acl_entry.role
                    user.tenant_id = user.tenant_id or acl_entry.tenant_name
                    user.app_access_status = (
                        user.app_access_status or acl_entry.app_access_status
                    )
                    user.provider_user_id = (
                        user.provider_user_id or acl_entry.provider_user_id
                    )
            except Exception as e:
                logger.warning(
                    "Skipping Cognito ACL backfill for sub=%s provider_user_id=%s email=%s: %s",
                    user.sub,
                    user.provider_user_id or "-",
                    user.email or "-",
                    e,
                )
        return user

    # ---------- users table writes (one transaction each, as before) ----------

    async def deactivate_user(self, user_id: str) -> bool:
        async with self._async_transaction() as session:
            return await UserRepository(session).deactivate_async(user_id)

    async def get_tenant_and_role(self, tenant_name: str, role_name: str):
        async with self._async_transaction() as session:
            return await UserRepository(session).get_tenant_and_role_async(
                tenant_name, role_name
            )

    async def update_user_role(self, user_id: str, new_role_id) -> bool:
        async with self._async_transaction() as session:
            return await UserRepository(session).update_role_async(user_id, new_role_id)

    async def create_user_if_not_exists(self, **values: Any) -> dict | None:
        async with self._async_transaction() as session:
            return await UserRepository(session).create_user_if_not_exists_async(
                **values
            )

    async def user_from_aad_claims(
        self, token: str, claims: dict[str, Any]
    ) -> User | None:
        """Build User from already-verified AAD token claims and ACL lookup.

        When group gating is configured, resolves the user's role from AD
        group membership. Deactivates existing users who are no longer in any
        mapped group (lazy revocation). Auto-provisions new users.
        """
        tenant_name = get_settings().deployment.tenant_name

        oid = claims.get("oid", "")
        sub = claims.get("sub", "")
        email = claims.get("preferred_username") or claims.get("upn", "")

        user = User(
            sub=sub,
            email=email,
            email_verified=True,
            groups=None,
            provider_user_id=oid,
        )

        (
            resolved_role,
            group_gating_active,
        ) = await self._group_roles.resolve_role_from_groups(token, oid)

        if group_gating_active and resolved_role is None:
            acl_entry = await self.acl.get_acl_entry_by_sub(sub)
            if not acl_entry and email:
                acl_entry = await self.acl.get_acl_entry_by_email(email)
            if acl_entry:
                logger.info(
                    f"[AAD Bearer] User {email} not in any mapped group -- "
                    f"deactivating (lazy revocation)"
                )
                await self.deactivate_user(acl_entry.id)
            return None

        if group_gating_active and resolved_role is not None:
            acl_entry = await self.acl.get_acl_entry_by_sub(sub)
            if not acl_entry and email:
                acl_entry = await self.acl.get_acl_entry_by_email(email)

            if acl_entry:
                if acl_entry.role != resolved_role:
                    logger.info(
                        f"[AAD Bearer] Role changed for {email}: "
                        f"{acl_entry.role} -> {resolved_role}"
                    )
                    tr = await self.get_tenant_and_role(
                        acl_entry.tenant_name, resolved_role
                    )
                    if tr:
                        _, new_role_id = tr
                        await self.update_user_role(acl_entry.id, new_role_id)

                user.role = resolved_role
                user.tenant_id = acl_entry.tenant_name
                user.app_access_status = acl_entry.app_access_status
                user.provider_user_id = acl_entry.provider_user_id or oid
                user.id = str(acl_entry.id)
            else:
                tr = await self.get_tenant_and_role(tenant_name, resolved_role)
                if not tr:
                    logger.error(
                        f"[AAD Bearer] Cannot resolve tenant/role for "
                        f"tenant={tenant_name}, role={resolved_role}"
                    )
                    return None
                tenant_id, role_id = tr
                acl_dict = await self.create_user_if_not_exists(
                    tenant_id=tenant_id,
                    role_id=role_id,
                    provider_user_id=oid,
                    email=email,
                )
                if acl_dict:
                    user.role = acl_dict["role"]
                    user.tenant_id = acl_dict["tenant_name"]
                    user.app_access_status = "active"
                    user.id = acl_dict["id"]
                else:
                    return None

            return user

        acl_entry = await self.acl.get_acl_entry_by_sub(sub)
        if not acl_entry and email:
            acl_entry = await self.acl.get_acl_entry_by_email(email)

        if acl_entry:
            user.role = acl_entry.role
            user.tenant_id = acl_entry.tenant_name
            user.app_access_status = acl_entry.app_access_status
            user.provider_user_id = acl_entry.provider_user_id or oid
        else:
            user.role = "user"
            user.app_access_status = "unclaimed"

        return user
