"""Helpers the field insights route modules share.

The services raise ``RequestRejected`` where the old code raised
``HTTPException``; ``as_http()`` turns it back into the identical
``HTTPException`` at the same point, so each route's own
``except HTTPException: raise`` / ``except Exception`` handling sees exactly
what it saw before.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

from fastapi import HTTPException

from control_plane.auth import User
from control_plane.features.field_insights import FieldInsights, RequestRejected


@contextmanager
def as_http() -> Iterator[None]:
    try:
        yield
    except RequestRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None


def _resolve_provider_user_id(
    user: User, provider_user_id_override: Optional[str]
) -> str:
    """The old ``hcp_directory.routes.shared._resolve_provider_user_id``: same
    answer, same 403 ``HTTPException``."""
    with as_http():
        return FieldInsights.resolve_provider_user_id(user, provider_user_id_override)
