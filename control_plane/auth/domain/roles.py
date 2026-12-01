"""Application roles, copied from ``libs.acls.acl_constants``."""

from __future__ import annotations

from enum import Enum


class BASE_APPLICATION_ROLES(str, Enum):
    SYSTEM_ADMIN_USER = "system_admin_user"
    acme_ADMIN_USER = "acme_admin_user"
    TENANT_ADMIN_USER = "tenant_admin_user"
    TENANT_ACCESS_ADMIN = "tenant_access_admin"
    acme_USER = "acme_user"
    USER = "user"


# The same enum under a plain name for new code.
Role = BASE_APPLICATION_ROLES


def is_crm_admin(role: str | None) -> bool:
    """Roles allowed to represent a CRM rep, shared with tenant settings."""
    return role in {
        BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
    }


# Roles that may administer tenant-level settings such as feature access
# (``/api/admin/feature_access``). Same set the agent/Polaris admin tools and
# ``is_crm_admin`` use; kept separate so the CRM rule can diverge on its own.
ADMIN_ROLES = frozenset(
    {
        BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
        BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
    }
)
