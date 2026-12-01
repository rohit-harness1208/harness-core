"""
User management service: create and delete users in the PostgreSQL users table.

Used by admin routes to allow authorized admins to manage users.

Copied from ``admin/services/user_management_service.py``. Changes: the
queries are repositories' (``UserManagementRepository`` and ``RoleRepository``
for auth's users and roles; tenancy's ``TenantRepository``,
``PersonaRepository`` and ``TenantSettingsRepository`` for the tenant,
personas, persona mappings and labels), unchanged. Each old session is a
``transaction()``: a function that committed and then read the saved row back
on the same session now commits one transaction and reads back in a second,
so a failed read-back still leaves the change saved (as before). The labels
are read in their own transaction each time, as the old helper opened its own
session. The client user directory is still the old registry (phase 10).
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from libs.logging.logging import get_logger

from control_plane.auth.repositories.roles import RoleRepository
from control_plane.auth.repositories.user_management import (
    UserManagementRepository,
)
from control_plane.database.engine import transaction
from control_plane.tenancy import client_user_directory
from control_plane.tenancy.repositories.personas import PersonaRepository
from control_plane.tenancy.repositories.tenant_settings import (
    TenantSettingsRepository,
)
from control_plane.tenancy.repositories.tenants import TenantRepository

logger = get_logger(__name__)

ALLOWED_ADMIN_ROLES = {
    "system_admin_user",
    "tenant_admin_user",
    "acme_admin_user",
    "tenant_access_admin",
}

_UNRESTRICTED = frozenset()  # sentinel: empty frozenset means "all roles allowed"

# Roles each admin tier is allowed to assign or manage (create / delete).
# Every entry in ALLOWED_ADMIN_ROLES MUST have a corresponding key here.
# _UNRESTRICTED ⇒ no restriction (system_admin_user / Super Admin).
ASSIGNABLE_ROLES: dict[str, frozenset[str]] = {
    "system_admin_user": _UNRESTRICTED,
    "acme_admin_user": frozenset({"tenant_admin_user", "acme_user", "user"}),
    "tenant_admin_user": frozenset({"user"}),
    "tenant_access_admin": frozenset({"user"}),
}

assert ALLOWED_ADMIN_ROLES == set(ASSIGNABLE_ROLES), (
    "ALLOWED_ADMIN_ROLES and ASSIGNABLE_ROLES keys must stay in sync"
)

VISIBLE_ROLES: dict[str, frozenset[str]] = {
    role: _UNRESTRICTED
    if assignable is _UNRESTRICTED
    else (assignable | frozenset({role}))
    for role, assignable in ASSIGNABLE_ROLES.items()
}


def _get_allowed_roles(admin_role: str) -> frozenset[str]:
    """Return the set of roles *admin_role* may manage, or raise on unknown roles (deny-by-default)."""
    if admin_role not in ASSIGNABLE_ROLES:
        raise PermissionError(f"Role '{admin_role}' is not authorized to manage users")
    return ASSIGNABLE_ROLES[admin_role]


def validate_role_assignment(admin_role: str, target_role_name: str) -> None:
    """Raise PermissionError if *admin_role* is not allowed to assign *target_role_name*."""
    allowed = _get_allowed_roles(admin_role)
    if allowed is _UNRESTRICTED:
        return
    if target_role_name not in allowed:
        raise PermissionError(
            f"A {admin_role} cannot assign the '{target_role_name}' role"
        )


def validate_role_management(admin_role: str, target_role_name: str) -> None:
    """Raise PermissionError if *admin_role* is not allowed to manage (delete) a user with *target_role_name*."""
    allowed = _get_allowed_roles(admin_role)
    if allowed is _UNRESTRICTED:
        return
    if target_role_name not in allowed:
        raise PermissionError(
            f"A {admin_role} cannot manage users with the '{target_role_name}' role"
        )


def _apply_labels(labels: dict[str, str], value: str | None) -> str | None:
    """Map an internal value to its display label, or return as-is if no mapping."""
    if value is None:
        return None
    return labels.get(value.lower(), value)


def _reverse_label(labels: dict[str, str], value: str | None) -> str | None:
    """Map a display label back to its internal value, or return as-is if no mapping."""
    if value is None:
        return None
    reverse = {v.lower(): k for k, v in labels.items()}
    return reverse.get(value.lower(), value)


def get_roles_for_tenant(tenant_name: str, admin_role: str) -> list[dict[str, Any]]:
    """List roles the requesting admin is allowed to assign for this tenant."""
    with transaction() as session:
        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            return []
        roles = RoleRepository(session).list_by_tenant(tenant_id)

        allowed = _get_allowed_roles(admin_role)
        return [
            {
                "role_name": r.role_name,
                "display_name": r.display_name,
            }
            for r in roles
            if allowed is _UNRESTRICTED or r.role_name in allowed
        ]


def list_users_for_tenant(tenant_name: str, admin_role: str) -> list[dict[str, Any]]:
    """List users in a tenant filtered to roles the requesting admin can see."""
    visible = VISIBLE_ROLES.get(admin_role)
    if visible is None:
        return []

    labels = get_user_management_labels(tenant_name)

    with transaction() as session:
        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            return []

        rows = UserManagementRepository(session).list_for_tenant(
            tenant_id, None if visible is _UNRESTRICTED else visible
        )
        return [
            {
                "id": str(user.id),
                "provider_user_id": user.provider_user_id,
                "email_id": user.email_id,
                "role_name": role_name,
                "role_display_name": role_display_name,
                "status": user.status,
                "app_access_status": _apply_labels(labels, user.app_access_status),
                "persona": _apply_labels(labels, persona_code),
                "created_at": user.created_at.isoformat() if user.created_at else None,
            }
            for user, role_name, role_display_name, persona_code in rows
        ]


def create_user(
    tenant_name: str,
    provider_user_id: str,
    role_name: str,
    admin_role: str,
    email_id: Optional[str] = None,
    status: str = "active",
    persona: Optional[str] = None,
) -> dict[str, Any]:
    """
    Create a new user in the users table.

    Args:
        tenant_name: Tenant name string from the authenticated admin's context.
        provider_user_id: OAuth provider user ID (e.g. 'bgoodell').
        role_name: Role name to assign (e.g. 'user', 'tenant_admin_user').
        admin_role: Role of the requesting admin (for privilege-escalation check).
        email_id: Optional user email.
        status: User status (default 'active').
        persona: Optional persona type (e.g. 'tam', 'hcp').

    Returns:
        Dict with the created user's details.

    Raises:
        ValueError: If tenant not found, role not found, or duplicate user.
        PermissionError: If the admin's role cannot assign the requested role.
    """
    validate_role_assignment(admin_role, role_name)

    # The old commit: the user and its persona mapping, all or nothing.
    with transaction() as session:
        users = UserManagementRepository(session)
        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            raise ValueError(f"Tenant '{tenant_name}' not found")

        role = RoleRepository(session).find_by_name(tenant_id, role_name)
        if not role:
            raise ValueError(f"Role '{role_name}' not found for tenant '{tenant_name}'")
        role_id = role.id

        existing_by_provider = users.find_by_provider_user_id(
            tenant_id, provider_user_id
        )
        if existing_by_provider:
            raise ValueError(f"User with unix_id '{provider_user_id}' already exists")

        if email_id:
            email_id = email_id.strip().lower()
            existing_by_email = users.find_by_email(email_id)
            if existing_by_email:
                raise ValueError(f"User with email '{email_id}' already exists")

        if persona:
            if not client_user_directory(tenant_name).is_valid_user(
                provider_user_id.strip(), persona=persona
            ):
                labels = get_user_management_labels(tenant_name)
                display_persona = _apply_labels(labels, persona) or persona.upper()
                raise ValueError(
                    f"User with unix_id '{provider_user_id}' not found in the {display_persona} directory."
                )

        new_user = users.add(
            users.new(
                tenant_id=tenant_id,
                provider_user_id=provider_user_id.strip(),
                email_id=email_id or None,
                role_id=role_id,
                status=status,
                app_access_status="active",
            )
        )
        resolved_persona = PersonaRepository(session).set_user_persona_mapping(
            tenant_id, new_user.id, persona
        )
        new_user.persona = resolved_persona
        new_user_id = new_user.id

    # After the old commit: ``session.refresh(new_user)``, then the expired
    # ``tenant`` and ``role`` rows read again as the response is built.
    with transaction() as session:
        new_user = UserManagementRepository(session).get(new_user_id)
        tenant_id = TenantRepository(session).reload_id(tenant_id)
        role_display_name = RoleRepository(session).get(role_id).display_name

        logger.info(
            f"Created user: provider_user_id={provider_user_id}, "
            f"tenant={tenant_name}, role={role_name}"
        )

        return {
            "id": str(new_user.id),
            "tenant_id": str(tenant_id),
            "tenant_name": tenant_name,
            "provider_user_id": new_user.provider_user_id,
            "email_id": new_user.email_id,
            "role_name": role_name,
            "role_display_name": role_display_name,
            "status": new_user.status,
            "persona": resolved_persona,
            "created_at": new_user.created_at.isoformat()
            if new_user.created_at
            else None,
        }


def update_user(
    tenant_name: str,
    user_id: str,
    admin_role: str,
    email_id: Optional[str] = None,
    role_name: Optional[str] = None,
    status: Optional[str] = None,
    persona: Optional[str] = None,
    app_access_status: Optional[str] = None,
    provider_user_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Update an existing user's fields. Only non-None fields are applied.

    Raises:
        ValueError: If user/tenant not found, duplicate email/provider_user_id, or invalid role.
        PermissionError: If the admin cannot manage the target user's current or new role.
    """
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid user ID format: '{user_id}'")

    # The old commit.
    with transaction() as session:
        users = UserManagementRepository(session)
        roles = RoleRepository(session)
        personas = PersonaRepository(session)

        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            raise ValueError(f"Tenant '{tenant_name}' not found")

        user = users.get(uid)
        if not user:
            raise ValueError(f"User with id '{user_id}' not found")

        if user.tenant_id != tenant_id:
            raise ValueError("Cannot update a user from a different tenant")

        current_role = roles.get(user.role_id)
        if current_role:
            validate_role_management(admin_role, current_role.role_name)

        old_values = {
            "provider_user_id": user.provider_user_id,
            "email_id": user.email_id,
            "role_name": current_role.role_name if current_role else None,
            "status": user.status,
            "persona": personas.get_user_persona_code(tenant_id, user.id),
            "app_access_status": user.app_access_status,
        }

        if role_name is not None:
            validate_role_assignment(admin_role, role_name)
            new_role = roles.find_by_name(tenant_id, role_name)
            if not new_role:
                raise ValueError(
                    f"Role '{role_name}' not found for tenant '{tenant_name}'"
                )
            user.role_id = new_role.id

        if provider_user_id is not None:
            provider_user_id = provider_user_id.strip()
            existing = users.find_other_by_provider_user_id(
                tenant_id, provider_user_id, uid
            )
            if existing:
                raise ValueError(
                    f"Another user with unix_id '{provider_user_id}' already exists"
                )
            user.provider_user_id = provider_user_id

        if email_id is not None:
            email_id = email_id.strip().lower() if email_id else None
            if email_id:
                existing = users.find_other_by_email(email_id, uid)
                if existing:
                    raise ValueError(
                        f"Another user with email '{email_id}' already exists"
                    )
            user.email_id = email_id or None

        if status is not None:
            user.status = status

        if persona is not None:
            if persona:
                pid = (
                    provider_user_id
                    if provider_user_id is not None
                    else user.provider_user_id
                )
                if not client_user_directory(tenant_name).is_valid_user(
                    pid.strip(), persona=persona
                ):
                    labels = get_user_management_labels(tenant_name)
                    display_persona = _apply_labels(labels, persona) or persona.upper()
                    raise ValueError(
                        f"User with unix_id '{pid}' not found in the {display_persona} directory."
                    )
            user.persona = personas.set_user_persona_mapping(
                tenant_id, user.id, persona
            )

        if app_access_status is not None:
            labels = get_user_management_labels(tenant_name)
            user.app_access_status = _reverse_label(labels, app_access_status) or None

    # After the old commit: ``session.refresh(user)``, the role read again,
    # the labels, then the expired ``tenant`` row read again for the persona.
    with transaction() as session:
        user = UserManagementRepository(session).get(uid)

        resolved_role = RoleRepository(session).get(user.role_id)
        labels = get_user_management_labels(tenant_name)
        tenant_id = TenantRepository(session).reload_id(tenant_id)

        new_values = {
            "provider_user_id": user.provider_user_id,
            "email_id": user.email_id,
            "role_name": resolved_role.role_name if resolved_role else None,
            "status": user.status,
            "persona": PersonaRepository(session).get_user_persona_code(
                tenant_id, user.id
            ),
            "app_access_status": user.app_access_status,
        }
        changed_fields = {
            k: {"old": old_values[k], "new": new_values[k]}
            for k in old_values
            if old_values[k] != new_values[k]
        }

        logger.info(f"Updated user: id={user_id}, tenant={tenant_name}")

        return {
            "id": str(user.id),
            "tenant_id": str(tenant_id),
            "tenant_name": tenant_name,
            "provider_user_id": user.provider_user_id,
            "email_id": user.email_id,
            "role_name": resolved_role.role_name if resolved_role else None,
            "role_display_name": resolved_role.display_name if resolved_role else None,
            "status": user.status,
            "app_access_status": _apply_labels(labels, user.app_access_status),
            "persona": _apply_labels(labels, new_values["persona"]),
            "created_at": user.created_at.isoformat() if user.created_at else None,
            "updated_at": user.updated_at.isoformat() if user.updated_at else None,
            "changed_fields": changed_fields,
        }


def delete_user(tenant_name: str, user_id: str, admin_role: str) -> dict[str, Any]:
    """
    Delete a user from the users table by UUID.

    Only deletes users belonging to the same tenant as the requesting admin,
    and only if the admin's role is permitted to manage the target user's role.

    Raises:
        ValueError: If tenant not found, user not found, or user belongs to a different tenant.
        PermissionError: If the admin's role cannot manage the target user's role.
    """
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid user ID format: '{user_id}'")

    with transaction() as session:
        users = UserManagementRepository(session)
        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            raise ValueError(f"Tenant '{tenant_name}' not found")

        user = users.get(uid)
        if not user:
            raise ValueError(f"User with id '{user_id}' not found")

        if user.tenant_id != tenant_id:
            raise ValueError("Cannot delete a user from a different tenant")

        target_role = RoleRepository(session).get(user.role_id)
        if not target_role:
            raise ValueError(
                f"Cannot resolve role for user '{user_id}'; refusing to proceed"
            )
        validate_role_management(admin_role, target_role.role_name)

        deleted_info = {
            "id": str(user.id),
            "tenant_id": str(tenant_id),
            "provider_user_id": user.provider_user_id,
            "email_id": user.email_id,
            "role_name": target_role.role_name,
            "persona": PersonaRepository(session).get_user_persona_code(
                tenant_id, user.id
            ),
        }

        users.delete(user)

    logger.info(
        f"Deleted user: id={user_id}, provider_user_id={deleted_info['provider_user_id']}, "
        f"tenant={tenant_name}"
    )

    return deleted_info


def list_personas_for_tenant(tenant_name: str) -> list[dict[str, Any]]:
    """List all personas for a tenant from the personas table."""
    with transaction() as session:
        tenant_id = TenantRepository(session).find_id_by_name(tenant_name)
        if not tenant_id:
            return []
        return PersonaRepository(session).list_codes_and_names(tenant_id)


USER_MANAGEMENT_LABELS_KEY = "user_management_labels"


def get_user_management_labels(tenant_name: str) -> dict[str, str]:
    """Return the display-label mapping for user management from tenant_settings."""
    with transaction() as session:
        row = TenantSettingsRepository(session).get_value_text(
            tenant_name, USER_MANAGEMENT_LABELS_KEY
        )

        if row is None:
            return {}
        return row if isinstance(row, dict) else {}


def log_audit_event(**fields: Any) -> bool:
    """``libs.database.audit_trail_repository.log_audit_event``: one audit row
    in its own transaction; never raises (``False`` on any failure, the commit
    included, as the old function caught its commit)."""
    from control_plane.auth.repositories.audit_trail import AuditTrailRepository

    try:
        with transaction() as session:
            return AuditTrailRepository(session).log_event(**fields)
    except Exception:
        logger.error("Failed to commit audit event", exc_info=True)
        return False


class UserManagement:
    """What the admin user-management routes call (sync; the routes hop each
    call onto a thread, as before)."""

    list_users_for_tenant = staticmethod(list_users_for_tenant)
    get_roles_for_tenant = staticmethod(get_roles_for_tenant)
    list_personas_for_tenant = staticmethod(list_personas_for_tenant)
    create_user = staticmethod(create_user)
    update_user = staticmethod(update_user)
    delete_user = staticmethod(delete_user)
    log_audit_event = staticmethod(log_audit_event)

    @staticmethod
    def user_directory(tenant: str) -> Any:
        """The client's user directory (its ``load_user_directory`` reloads it)."""
        return client_user_directory(tenant)
