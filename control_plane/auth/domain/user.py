"""The signed-in user, as sessions and bearer tokens carry them.

Copied from ``libs.commons.auth.cognito.User``: same nine fields, same
defaults, and mutable as before (login fills ``id``, ``role`` and the rest in
after the identity provider answers). ``Tokens`` is the identity socket's own
type; it has the same fields and defaults as the old one.
"""

from __future__ import annotations

from dataclasses import dataclass

from control_plane.connectors.identity.base import Tokens


@dataclass
class User:
    sub: str
    email: str
    email_verified: bool = False
    groups: str | None = None
    provider_user_id: str | None = None
    role: str | None = None
    tenant_id: str | None = None
    app_access_status: str | None = None
    id: str | None = None  # users table UUID (populated from ACL on login)


__all__ = ["Tokens", "User"]
