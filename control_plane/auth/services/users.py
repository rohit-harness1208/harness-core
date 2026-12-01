"""From a login (provider) user id to the user's ``users.id``.

Copied from ``libs.database.user_repository.get_acl_entry_by_provider_user_id``
and the way its callers (session recovery, persona lookups) take the ``id``
from it: case-insensitive, the first ``active`` row wins, not scoped to a
tenant (as before). One transaction per lookup.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

from control_plane.auth.repositories.users import UserRepository
from control_plane.database import engine


class UserLookupService:
    def __init__(
        self, *, transaction: Callable[[], AbstractContextManager[Any]] | None = None
    ) -> None:
        self._transaction = transaction or engine.transaction

    def get_acl_entry_by_provider_user_id(
        self, provider_user_id: str | None
    ) -> dict[str, Any] | None:
        """The users row (ACL entry dict) for a provider user id, or None."""
        if not provider_user_id:
            return None
        with self._transaction() as session:
            return UserRepository(session).get_by_provider_user_id(provider_user_id)

    def user_id_by_provider_user_id(self, provider_user_id: str | None) -> str | None:
        """``users.id`` (as a string) for a provider user id, or None."""
        entry = self.get_acl_entry_by_provider_user_id(provider_user_id)
        return str(entry["id"]) if entry else None
