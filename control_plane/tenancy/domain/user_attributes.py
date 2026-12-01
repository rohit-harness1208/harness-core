"""Where feature-flag conditions get a user's persona, TA and sub-TAs from.

Each client's user directory returns a dict in its own shape (one has
``persona_code``/``ta``/``sub_tas``, another ``persona``/``therapeutic_area_code``
and no ``ta``), so tenancy does not read users itself: the client supplies a
``UserAttributeSource`` and the flag rules read the keys they know.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class UserAttributeSource(Protocol):
    def get_user_data(self, tenant: str, user_id: str) -> dict[str, Any] | None:
        """The user's attributes, looked up by provider user id; None if unknown."""
        ...
