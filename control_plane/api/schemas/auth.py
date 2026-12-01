"""Request bodies of the ``/auth`` routes.

Copied from ``authentication.routes.auth`` (``RefreshTokenRequest``), same
field and validation.
"""

from __future__ import annotations

from pydantic import BaseModel


class RefreshTokenRequest(BaseModel):
    refresh_token: str


__all__ = ["RefreshTokenRequest"]
