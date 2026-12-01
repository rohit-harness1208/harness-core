"""A login session as stored in Redis, copied from ``libs.commons.auth.sessions``.

The JSON written by ``to_dict`` is the same as before, so sessions created by
the old code are read by this one and the reverse.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from control_plane.auth.domain.user import Tokens, User

# The session (and its refresh token) live 10 days: access tokens last an hour
# but can be refreshed for as long as the session exists.
SESSION_TTL_SECONDS = 10 * 24 * 3600


@dataclass
class Session:
    session_id: str
    user: User
    tokens: Tokens
    created_at: datetime
    expires_at: datetime  # When the SESSION expires (10 days from creation)

    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    def to_dict(self) -> dict:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["expires_at"] = self.expires_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Session:
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["expires_at"] = datetime.fromisoformat(data["expires_at"])

        # Drop fields not in the dataclass (e.g. token_expires_at from old sessions)
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        data = {k: v for k, v in data.items() if k in known_fields}

        data["user"] = User(**data["user"])
        data["tokens"] = Tokens(**data["tokens"])

        return cls(**data)
