"""Users of a persona (e.g. TAM), cached in Redis for fast membership checks.

Copied from ``libs.seeders.persona_cache_service``. Same Redis structure:

- Key: ``harness:<tenant>:<persona>:metadata`` (the ``harness`` prefix is fixed,
  not the product code, as before)
- Type: hash, provider_user_id -> JSON metadata, 300s TTL
- Special field ``__cache_info__``: last refresh, count, tenant, persona

The users come from ``load_users`` / ``load_users_async`` (in production,
``UserRepository.get_users_by_persona*`` in a transaction, which reads the
persona mapping through tenancy). Errors are logged and give an empty answer,
as before. The sync methods need a sync ``redis.Redis``.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from libs.logging.logging import get_logger

from control_plane.auth.repositories import redis_clients

logger = get_logger(__name__)

LoadUsers = Callable[[str, str, str], list[dict]]
LoadUsersAsync = Callable[[str, str, str], Awaitable[list[dict]]]


class PersonaCacheRepository:
    CACHE_TTL: int = 300  # 5 minutes
    CACHE_INFO_KEY: str = "__cache_info__"

    def __init__(
        self,
        redis: Any,
        load_users: LoadUsers,
        load_users_async: LoadUsersAsync,
    ) -> None:
        self.redis = redis
        self._load_users = load_users
        self._load_users_async = load_users_async

    @classmethod
    def from_settings(
        cls, load_users: LoadUsers, load_users_async: LoadUsersAsync
    ) -> PersonaCacheRepository:
        return cls(redis_clients.sync_client(), load_users, load_users_async)

    def _get_redis_key(self, tenant_id: str, persona: str) -> str:
        """``harness:<tenant_id>:<persona>:metadata``"""
        return f"harness:{tenant_id}:{persona}:metadata"

    async def get_users_by_persona_from_db(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> list[dict]:
        """Fetch users with specific persona from PostgreSQL (async)."""
        try:
            logger.info(
                f"Fetching users with persona '{persona}' for tenant '{tenant_id}'"
            )
            items = await self._load_users_async(tenant_id, persona, status)
            logger.info(
                f"Found {len(items)} users with persona '{persona}' in tenant '{tenant_id}'"
            )
            return items
        except Exception as e:
            logger.error(
                f"Error fetching users with persona '{persona}' for tenant '{tenant_id}': {e}",
                exc_info=True,
            )
            return []

    def _refresh_persona_cache_sync(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> int:
        """Refresh the Redis cache for a specific persona from PostgreSQL (sync)."""
        try:
            users = self._load_users(tenant_id, persona, status)
            return self._write_persona_cache_to_redis(tenant_id, persona, users)
        except Exception as e:
            logger.error(
                f"Error refreshing persona cache for '{persona}' in tenant '{tenant_id}': {e}",
                exc_info=True,
            )
            return 0

    def _write_persona_cache_to_redis(
        self, tenant_id: str, persona: str, users: list[dict]
    ) -> int:
        """Write user list to Redis hash (shared by sync and async refresh)."""
        redis_key = self._get_redis_key(tenant_id, persona)
        hash_data = {}
        user_count = 0
        for user in users:
            provider_user_id = user.get("provider_user_id")
            if not provider_user_id:
                continue
            metadata = {
                "provider_user_id": provider_user_id,
                "email_id": user.get("email_id"),
                "role": user.get("role"),
                "status": user.get("status"),
                "tenant_name": user.get("tenant_name"),
                "persona": user.get("persona"),
            }
            hash_data[provider_user_id] = json.dumps(metadata)
            user_count += 1
        cache_info = {
            "last_refresh": datetime.now(timezone.utc).isoformat(),
            "count": user_count,
            "tenant_name": tenant_id,
            "persona": persona,
        }
        hash_data[self.CACHE_INFO_KEY] = json.dumps(cache_info)
        pipe = self.redis.pipeline()
        pipe.delete(redis_key)
        if hash_data:
            pipe.hset(redis_key, mapping=hash_data)
            if self.CACHE_TTL:
                pipe.expire(redis_key, self.CACHE_TTL)
        pipe.execute()
        logger.info(
            f"Cached {user_count} {persona} users for tenant '{tenant_id}' "
            f"in Redis hash '{redis_key}'"
        )
        return user_count

    async def refresh_persona_cache(
        self, tenant_id: str, persona: str, status: str = "active"
    ) -> int:
        """Refresh the cache from PostgreSQL (async; e.g. on login). Returns the count."""
        try:
            users = await self.get_users_by_persona_from_db(tenant_id, persona, status)
            return self._write_persona_cache_to_redis(tenant_id, persona, users)
        except Exception as e:
            logger.error(
                f"Error refreshing persona cache for '{persona}' in tenant '{tenant_id}': {e}",
                exc_info=True,
            )
            return 0

    def _is_cache_valid(self, redis_key: str) -> bool:
        """A cache with only __cache_info__ is valid (no users of that persona)."""
        return self.redis.hexists(redis_key, self.CACHE_INFO_KEY)

    def get_persona_users(self, tenant_id: str, persona: str) -> set[str]:
        """provider_user_ids of the persona; refreshes the cache once if missing."""
        redis_key = self._get_redis_key(tenant_id, persona)

        try:
            if self._is_cache_valid(redis_key):
                all_fields = self.redis.hkeys(redis_key)
                user_ids = {f for f in all_fields if f != self.CACHE_INFO_KEY}

                logger.debug(
                    f"Found {len(user_ids)} {persona} users in cache for tenant '{tenant_id}'"
                )
                return user_ids

            # Cache miss - refresh from PostgreSQL (sync path; no async engine in thread)
            logger.info(
                f"Cache miss for {persona} users in tenant '{tenant_id}', refreshing from PostgreSQL"
            )
            self._refresh_persona_cache_sync(tenant_id, persona)

            # Try again after refresh
            all_fields = self.redis.hkeys(redis_key)
            return (
                {f for f in all_fields if f != self.CACHE_INFO_KEY}
                if all_fields
                else set()
            )

        except Exception as e:
            logger.error(
                f"Error getting {persona} users from cache for tenant '{tenant_id}': {e}",
                exc_info=True,
            )
            return set()

    def is_user_persona(
        self, tenant_id: str, persona: str, provider_user_id: str
    ) -> bool:
        """Whether the user has the persona (cached; refreshes once if the key is missing)."""
        if not provider_user_id:
            return False

        redis_key = self._get_redis_key(tenant_id, persona)

        try:
            # O(1) Hash field existence check
            exists = self.redis.hexists(redis_key, provider_user_id)

            if not exists:
                # Check if cache exists, if not refresh and retry
                if not self.redis.exists(redis_key):
                    self._refresh_persona_cache_sync(tenant_id, persona)
                    exists = self.redis.hexists(redis_key, provider_user_id)

            return bool(exists)

        except Exception as e:
            logger.error(
                f"Error checking persona membership for user '{provider_user_id}': {e}",
                exc_info=True,
            )
            return False

    def get_cache_metadata(self, tenant_id: str, persona: str) -> dict | None:
        """Get cache metadata including last refresh time."""
        redis_key = self._get_redis_key(tenant_id, persona)

        try:
            cache_info_json = self.redis.hget(redis_key, self.CACHE_INFO_KEY)
            if cache_info_json:
                return json.loads(cache_info_json)
            return None
        except Exception as e:
            logger.error(f"Error getting cache metadata: {e}")
            return None

    async def ensure_cache_fresh(self, tenant_id: str, persona: str) -> bool:
        """Refresh the cache if it is missing or has no TTL. True if refreshed."""
        redis_key = self._get_redis_key(tenant_id, persona)

        try:
            ttl = self.redis.ttl(redis_key)

            # ttl = -2 means key doesn't exist
            # ttl = -1 means key exists but no TTL (shouldn't happen with our code)
            # ttl > 0 means key exists with TTL remaining
            if ttl == -2 or ttl == -1:
                logger.info(
                    f"Persona cache for '{persona}' in tenant '{tenant_id}' is expired or missing, refreshing..."
                )
                await self.refresh_persona_cache(tenant_id, persona)
                return True

            logger.debug(
                f"Persona cache for '{persona}' in tenant '{tenant_id}' is fresh (TTL: {ttl}s)"
            )
            return False

        except Exception as e:
            logger.error(f"Error checking cache freshness: {e}", exc_info=True)
            return False

    def clear_persona_cache(self, tenant_id: str, persona: str) -> bool:
        """Clear the cache for a specific persona."""
        redis_key = self._get_redis_key(tenant_id, persona)

        try:
            self.redis.delete(redis_key)
            logger.info(f"Cleared cache for {persona} users in tenant '{tenant_id}'")
            return True
        except Exception as e:
            logger.error(f"Error clearing persona cache: {e}")
            return False

    # Convenience methods for TAM persona
    def get_tam_users(self, tenant_id: str) -> set[str]:
        """Get set of TAM provider_user_ids for a tenant."""
        return self.get_persona_users(tenant_id, "tam")

    def is_tam(self, tenant_id: str, provider_user_id: str) -> bool:
        """Check if a user is a TAM (cached lookup)."""
        return self.is_user_persona(tenant_id, "tam", provider_user_id)

    def refresh_tam_cache(self, tenant_id: str) -> int:
        """Refresh TAM cache for a tenant (sync)."""
        return self._refresh_persona_cache_sync(tenant_id, "tam")

    def refresh_cache_for_persona(self, tenant_id: str, persona: str) -> int:
        """Refresh cache for a persona (sync)."""
        return self._refresh_persona_cache_sync(tenant_id, persona)

    async def ensure_tam_cache_fresh(self, tenant_id: str) -> bool:
        """Ensure TAM cache is fresh. Call this on login (async)."""
        return await self.ensure_cache_fresh(tenant_id, "tam")
