import json
import os
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

import redis.asyncio as aioredis

from libs.logging.logging import get_logger

from .cognito import Tokens, User

logger = get_logger(__name__)


@dataclass
class Session:
    session_id: str
    user: User
    tokens: Tokens
    created_at: datetime
    expires_at: datetime  # When the SESSION expires (10 days from creation)

    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["expires_at"] = self.expires_at.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "Session":
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["expires_at"] = datetime.fromisoformat(data["expires_at"])

        # Drop fields not in the dataclass (e.g. token_expires_at from old sessions)
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        data = {k: v for k, v in data.items() if k in known_fields}

        data["user"] = User(**data["user"])
        data["tokens"] = Tokens(**data["tokens"])

        return cls(**data)


class RedisSessionStore:
    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.redis = aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=2,
            socket_connect_timeout=2,
        )
        self.prefix = "session:"
        self.refresh_token_prefix = "refresh_token:"

    def _key(self, session_id: str) -> str:
        """Get Redis key for session"""
        return f"{self.prefix}{session_id}"

    def _refresh_token_key(self, session_id: str) -> str:
        """Get Redis key for refresh token"""
        return f"{self.refresh_token_prefix}{session_id}"

    def _get_session_ttl(self) -> int:
        """Get session TTL - should match refresh token validity.

        The session stores both access tokens (1hr expiry) and refresh tokens (30 days in Cognito).
        We keep the session alive for 10 days because:
        - Access tokens can be refreshed using the refresh token
        - The session itself should live as long as we can potentially refresh
        - 10 days is a reasonable balance between security and UX
        """
        return 10 * 24 * 3600  # 10 days in seconds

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

    async def get(self, session_id: str) -> Optional[Session]:
        """Get session by ID with auto-recovery from refresh token"""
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
            return await self._recover_session_from_refresh_token(session_id)

        except Exception:
            ##TODO: Add sentry over here with handling...
            return None

    async def _recover_session_from_refresh_token(
        self, session_id: str
    ) -> Optional[Session]:
        """Attempt to recover session using stored refresh token"""
        try:
            refresh_token = await self.redis.get(self._refresh_token_key(session_id))
            if not refresh_token:
                return None

            from .cognito import cognito

            new_tokens = await cognito.refresh_tokens(refresh_token)
            user = await cognito.get_user(new_tokens.access_token)

            try:
                if user.provider_user_id:
                    from libs.database.user_repository import (
                        get_acl_entry_by_provider_user_id,
                    )

                    acl_entry = get_acl_entry_by_provider_user_id(user.provider_user_id)
                    if acl_entry:
                        user.id = str(acl_entry["id"])
            except Exception as e:
                logger.warning(
                    f"Failed to populate user.id during session recovery: {e}"
                )

            # Recreate session with same session_id
            session = self._create_session_object(session_id, user, new_tokens)

            session_ttl = self._get_session_ttl()
            await self.redis.setex(
                self._key(session_id),
                session_ttl,
                json.dumps(session.to_dict()),
            )

            if hasattr(new_tokens, "refresh_token") and new_tokens.refresh_token:
                refresh_token_ttl = self._get_refresh_token_ttl()
                await self.redis.setex(
                    self._refresh_token_key(session_id),
                    refresh_token_ttl,
                    new_tokens.refresh_token,
                )

            return session

        except Exception as e:
            logger.warning(
                f"Failed to recover session {session_id}... from refresh token: {e}"
            )
            await self.redis.delete(self._refresh_token_key(session_id))
            return None

    async def delete(self, session_id: str) -> bool:
        """Delete session and associated refresh token"""
        session_deleted = bool(await self.redis.delete(self._key(session_id)))
        refresh_deleted = bool(
            await self.redis.delete(self._refresh_token_key(session_id))
        )
        return session_deleted or refresh_deleted


def create_session_store():
    """Create session store - Redis required"""
    try:
        store = RedisSessionStore()
        return store
    except Exception as e:
        logger.error(f"Redis connection failed: {e}")
        raise RuntimeError(
            f"Redis is required for session storage but is not available: {e}"
        )


# Cookie helper
class Cookies:
    COOKIE_NAME = "harness_session"
    environment = os.environ.get("ENVIRONMENT")
    samesite = "none"
    if environment == "dev":
        samesite = "none"

    @staticmethod
    def get_cookie_domains():
        """Get list of domains to set cookies for based on ALLOWED_ORIGINS"""
        domains = set()

        # Parse domains from ALLOWED_ORIGINS
        allowed_origins = os.environ.get("ALLOWED_ORIGINS", "")
        origins = [
            origin.strip() for origin in allowed_origins.split(",") if origin.strip()
        ]

        for origin in origins:
            if origin.startswith("http://") or origin.startswith("https://"):
                # Extract domain from URL
                from urllib.parse import urlparse

                parsed = urlparse(origin)
                hostname = parsed.hostname

                if hostname:
                    if hostname == "localhost":
                        domains.add("localhost")
                    else:
                        parts = hostname.split(".")
                        if len(parts) >= 2:
                            root_domain = ".".join(parts[-2:])  # Get last 2 parts
                            domains.add(f".{root_domain}")
        return list(domains)

    @staticmethod
    def set_cookie(session_id: str, max_age: int = 10 * 24 * 3600) -> Dict:
        """Set session cookie.

        Args:
            session_id: The session ID to store in the cookie
            max_age: Cookie lifetime in seconds (default: 10 days to match session TTL)
        """
        return {
            "key": Cookies.COOKIE_NAME,
            "value": session_id,
            "max_age": max_age,  # Use the parameter, not hardcoded value
            "httponly": True,
            "secure": True,  # HTTPS only in production
            "samesite": Cookies.samesite,
            "path": "/",
        }

    @staticmethod
    def clear_cookie() -> Dict:
        return {
            "key": Cookies.COOKIE_NAME,
            "value": "",
            "max_age": 0,
            "httponly": True,
            "secure": True,
            "samesite": Cookies.samesite,
            "path": "/",
        }

    @staticmethod
    def clear_cookie_with_domain(domain: str) -> Dict:
        """Clear cookie for a specific domain"""
        return {
            "key": Cookies.COOKIE_NAME,
            "value": "",
            "max_age": 0,
            "httponly": True,
            "secure": True,
            "samesite": Cookies.samesite,
            "path": "/",
            "domain": domain,
        }


# Global session store - lazy initialization
sessions = None


def get_session_store():
    """Get session store with lazy initialization"""
    global sessions
    if sessions is None:
        sessions = create_session_store()
    return sessions
