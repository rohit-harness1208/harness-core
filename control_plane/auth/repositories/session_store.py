"""Login sessions in Redis, copied from ``libs.commons.auth.sessions``.

Same keys, values and TTLs as before, so old and new processes share
sessions: ``session:<id>`` holds the session JSON and ``refresh_token:<id>``
the refresh token, both for 10 days (``setex``).

Recovering a missing session from its refresh token needs the identity
provider and the users table, so it lives in ``services/authentication.py``:
``get`` takes it as ``recover``, and ``recreate`` / ``discard_refresh_token``
are the Redis writes it makes.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from control_plane.auth.domain.session import SESSION_TTL_SECONDS, Session
from control_plane.auth.domain.user import Tokens, User
from control_plane.auth.repositories import redis_clients

SESSION_PREFIX = "session:"
REFRESH_TOKEN_PREFIX = "refresh_token:"

Recover = Callable[[str], Awaitable[Session | None]]


class SessionStore:
    def __init__(self, redis: Any) -> None:
        """``redis`` is a ``redis.asyncio.Redis`` with ``decode_responses``."""
        self.redis = redis
        self.prefix = SESSION_PREFIX
        self.refresh_token_prefix = REFRESH_TOKEN_PREFIX

    @classmethod
    def from_settings(cls) -> SessionStore:
        return cls(redis_clients.async_client())

    def _key(self, session_id: str) -> str:
        """Get Redis key for session"""
        return f"{self.prefix}{session_id}"

    def _refresh_token_key(self, session_id: str) -> str:
        """Get Redis key for refresh token"""
        return f"{self.refresh_token_prefix}{session_id}"

    def _get_session_ttl(self) -> int:
        """The session lives as long as its access token can be refreshed: 10 days."""
        return SESSION_TTL_SECONDS

    def _get_refresh_token_ttl(self) -> int:
        """Get refresh token TTL - same as session TTL for consistency"""
        return self._get_session_ttl()

    def _create_session_object(
        self, session_id: str, user: User, tokens: Tokens
    ) -> Session:
        """Create a Session object with consistent timestamp handling"""
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=self._get_session_ttl())

        return Session(
            session_id=session_id,
            user=user,
            tokens=tokens,
            created_at=now,
            expires_at=expires_at,
        )

    async def create(self, user: User, tokens: Tokens) -> Session:
        """Create new session"""
        session_id = secrets.token_urlsafe(32)
        session = self._create_session_object(session_id, user, tokens)

        # Store session in Redis with TTL matching refresh token validity (10 days)
        # Note: tokens.expires_in is the ACCESS token expiry (typically 1 hour),
        # but the session should live longer since we can refresh the access token
        session_ttl = self._get_session_ttl()
        await self.redis.setex(
            self._key(session_id), session_ttl, json.dumps(session.to_dict())
        )

        # Store refresh token with same TTL
        refresh_token_ttl = self._get_refresh_token_ttl()
        await self.redis.setex(
            self._refresh_token_key(session_id), refresh_token_ttl, tokens.refresh_token
        )

        return session

    async def get(
        self, session_id: str, recover: Recover | None = None
    ) -> Session | None:
        """The session; a missing one is passed to ``recover`` (if given).

        An expired session is deleted. Any error gives ``None``.
        """
        try:
            data = await self.redis.get(self._key(session_id))
            if data:
                session_dict = json.loads(data)
                session = Session.from_dict(session_dict)

                # Double-check expiration
                if session.is_expired():
                    await self.delete(session_id)
                    return None

                return session
            # Session not found, try to recover from refresh token
            if recover is None:
                return None
            return await recover(session_id)

        except Exception:
            ##TODO: Add sentry over here with handling...
            return None

    async def get_refresh_token(self, session_id: str) -> str | None:
        """The refresh token stored for the session, or ``None``."""
        return await self.redis.get(self._refresh_token_key(session_id))

    async def recreate(self, session_id: str, user: User, tokens: Tokens) -> Session:
        """Store a new session under the same id (after a refresh-token recovery).

        The refresh token is replaced only when ``tokens`` carries one.
        """
        session = self._create_session_object(session_id, user, tokens)

        session_ttl = self._get_session_ttl()
        await self.redis.setex(
            self._key(session_id),
            session_ttl,
            json.dumps(session.to_dict()),
        )

        if hasattr(tokens, "refresh_token") and tokens.refresh_token:
            refresh_token_ttl = self._get_refresh_token_ttl()
            await self.redis.setex(
                self._refresh_token_key(session_id),
                refresh_token_ttl,
                tokens.refresh_token,
            )

        return session

    async def discard_refresh_token(self, session_id: str) -> None:
        """Forget the refresh token (after a failed recovery)."""
        await self.redis.delete(self._refresh_token_key(session_id))

    async def delete(self, session_id: str) -> bool:
        """Delete session and associated refresh token"""
        session_deleted = bool(await self.redis.delete(self._key(session_id)))
        refresh_deleted = bool(
            await self.redis.delete(self._refresh_token_key(session_id))
        )
        return session_deleted or refresh_deleted
