"""The identity providers' signing keys, cached per provider for an hour.

Copied from ``libs.commons.auth.bearer_auth`` (``_fetch_jwks`` and the
``get_*_signing_key`` helpers). As before:

- one module-level cache per provider (``"cognito"``, ``"aad"``), keyed by
  ``kid``, refetched once it is an hour old;
- a ``kid`` missing from fresh cached keys is rejected; it does NOT trigger a
  refetch (new keys are picked up when the hour is over);
- a failed fetch leaves the cache as it was and raises.

The fetch itself is the connector's ``signing_keys()``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import httpx
from jwt.algorithms import RSAAlgorithm
from libs.logging.logging import get_logger

from control_plane.auth.domain.errors import NotAuthenticated, SigningKeysUnavailable

logger = get_logger(__name__)

COGNITO = "cognito"
AAD = "aad"
CACHE_TTL = timedelta(hours=1)

# Shown in the "Key ID not found in ... JWKS" rejection.
_PROVIDER_LABELS = {COGNITO: "Cognito", AAD: "AAD"}


class KeySource(Protocol):
    jwks_url: str

    async def signing_keys(self) -> dict[str, dict]: ...


def _empty_cache() -> dict[str, Any]:
    return {"keys": {}, "expires_at": datetime.now(timezone.utc)}


# ---------- JWKS caches (per-provider) ----------
_caches: dict[str, dict[str, Any]] = {COGNITO: _empty_cache(), AAD: _empty_cache()}


def reset() -> None:
    """Forget every cached key (for tests)."""
    for provider in _caches:
        _caches[provider] = _empty_cache()


async def signing_keys(provider: str, source: KeySource) -> dict[str, dict]:
    """The provider's keys by ``kid``, from the cache while it is under an hour old."""
    cache = _caches[provider]
    if datetime.now(timezone.utc) < cache["expires_at"]:
        return cache["keys"]

    url = source.jwks_url
    try:
        keys_dict = await source.signing_keys()
        cache["keys"] = keys_dict
        cache["expires_at"] = datetime.now(timezone.utc) + CACHE_TTL
        return keys_dict

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching JWKS from {url}: {e}")
        raise SigningKeysUnavailable("Failed to fetch signing keys")
    except httpx.RequestError as e:
        logger.error(f"Network error fetching JWKS from {url}: {e}")
        raise SigningKeysUnavailable("Failed to fetch signing keys")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error from {url}: {e}")
        raise SigningKeysUnavailable("Invalid JWKS response")


async def signing_key(provider: str, source: KeySource, kid: str) -> Any:
    """The public key for ``kid``; ``NotAuthenticated`` if the provider has none."""
    jwks = await signing_keys(provider, source)
    if kid not in jwks:
        raise NotAuthenticated(f"Key ID not found in {_PROVIDER_LABELS[provider]} JWKS")
    return RSAAlgorithm.from_jwk(jwks[kid])
