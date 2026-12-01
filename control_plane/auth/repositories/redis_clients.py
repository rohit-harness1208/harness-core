"""Redis clients for auth's Redis repositories, with the old client options.

Each old caller built its own client from ``REDIS_URL``; the options it used
are kept per use:

- sessions and the access middleware (async): ``decode_responses`` and 2s
  socket and connect timeouts (``libs.commons.auth.sessions``,
  ``libs.acls.acl_middleware``)
- scope checks and the persona cache (sync): ``decode_responses`` only
  (``libs.acls.acl_service``, ``libs.seeders.persona_cache_service``)
- the role seeder (sync): ``decode_responses`` and retries on DNS errors
  (``libs.seeders.seed_default_role``)

Nothing connects until the first command.
"""

from __future__ import annotations

import socket

import redis
import redis.asyncio as aioredis
from redis.backoff import ExponentialBackoff
from redis.retry import Retry

from control_plane.config import get_settings

SOCKET_TIMEOUT_SECONDS = 2


def async_client() -> aioredis.Redis:
    """Async client with 2s timeouts (sessions, access middleware)."""
    return aioredis.from_url(
        get_settings().redis.url,
        decode_responses=True,
        socket_timeout=SOCKET_TIMEOUT_SECONDS,
        socket_connect_timeout=SOCKET_TIMEOUT_SECONDS,
    )


def sync_client() -> redis.Redis:
    """Sync client without timeouts (scope checks, persona cache)."""
    return redis.from_url(get_settings().redis.url, decode_responses=True)


def seeder_client() -> redis.Redis:
    """Sync client that retries DNS failures (role seeding)."""
    # DNS errors are raised before redis-py wraps them as ConnectionError.
    # Include gaierror so a transient resolver failure is retried too.
    return redis.from_url(
        get_settings().redis.url,
        decode_responses=True,
        retry=Retry(
            ExponentialBackoff(base=0.5, cap=2),
            3,
            supported_errors=(socket.gaierror,),
        ),
        retry_on_error=[socket.gaierror],
    )
