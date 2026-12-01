"""Whose a tool is: a tenant, and (by default) one user in it."""

from __future__ import annotations

import dataclasses
import re
from typing import Optional

from control_plane.agent.adaptive.domain.errors import NoIdentity

#: ``fullmatch`` (``$`` would accept a trailing newline).
_ID = re.compile(r"[A-Za-z0-9._:@+\-]{1,128}")


@dataclasses.dataclass(frozen=True)
class Scope:
    """``user_id`` None is the tenant-wide scope (read-only in phase 1)."""

    tenant_id: str
    user_id: Optional[str] = None

    def __post_init__(self) -> None:
        for label, value in (("tenant", self.tenant_id), ("user", self.user_id)):
            if value is None and label == "user":
                continue
            if not isinstance(value, str) or not _ID.fullmatch(value):
                raise NoIdentity(
                    f"no usable {label} identity",
                    hint="tools are stored per tenant and user; none was supplied",
                )

    @property
    def is_tenant(self) -> bool:
        return self.user_id is None

    @property
    def key(self) -> str:
        return f"{self.tenant_id}/{self.user_id or '*'}"

    def tenant_scope(self) -> Scope:
        return Scope(self.tenant_id)


__all__ = ["Scope"]
