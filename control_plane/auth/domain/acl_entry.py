"""A row of the users table as login sees it.

Copied from ``authentication.services.acl_service.AclEntry``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AclEntry:
    id: str
    tenant_name: str
    email_id: str
    role: str
    status: str
    app_access_status: str | None = None
    provider_user_id: str | None = None
    persona: str | None = None
