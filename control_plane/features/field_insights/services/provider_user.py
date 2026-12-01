"""Shared enums and helpers for HCP directory routes (v1 and v2).

Copied from ``hcp_directory/routes/shared.py`` (a helper that lived in a route
file; the HCP directory, alignments, alerts, territory and rep dashboard use
it, analytics' scorecard later). Changes: the admin-override refusal raises
``RequestRejected`` (same 403 and detail) instead of ``HTTPException``; the
routes turn it back into the same ``HTTPException``. ``User`` and the role
names are the auth copies.
"""

from enum import Enum
from typing import Optional

from control_plane.auth import Role as BASE_APPLICATION_ROLES
from control_plane.auth import User
from control_plane.features.field_insights.domain.errors import RequestRejected


class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"


class EntityType(str, Enum):
    HCP = "hcp"
    SITE = "site"


class ViewScope(str, Enum):
    REGION = "region"
    EXPANDED = "expanded"
    ALIGNMENT = "alignment"
    ECOSYSTEM = "ecosystem"
    ALL = "all"


class AlignmentEntityType(str, Enum):
    """Entity kind for ``/v2/alignments`` search. Uppercase to match the
    HCP/HCO vocabulary of that endpoint's contract (distinct from the
    lowercase ``EntityType`` used by the ``/v2/hcp`` directory list)."""

    HCP = "HCP"
    HCO = "HCO"


_ADMIN_ROLES = {
    BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
    BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
    BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
}


def _resolve_provider_user_id(
    user: User, provider_user_id_override: Optional[str]
) -> str:
    """Return the effective provider_user_id, enforcing admin access for overrides."""
    if (
        not provider_user_id_override
        or provider_user_id_override == user.provider_user_id
    ):
        return user.provider_user_id

    if user.role not in _ADMIN_ROLES:
        raise RequestRejected(
            status_code=403,
            detail="Access denied: You don't have permission to view another field user's HCPs",
        )

    return provider_user_id_override
