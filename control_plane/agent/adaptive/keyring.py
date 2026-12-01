"""Key rings (adapters of ``KeyRing``): where the integrity keys come from.

- ``StaticKeyRing``: HMAC-SHA256 over secrets given at construction. The dev
  adapter, and what the KMS ring wraps once it has fetched its data keys.
  Each purpose gets its own subkey (``HMAC(secret, purpose)``), so a MAC made
  for one purpose never verifies for another.
- ``KmsKeyRing``: envelope keys. The settings hold data keys *wrapped by KMS*
  (ciphertext, useless alone); at start the ring unwraps them once through the
  injected ``decrypt`` callable and then signs locally, so verifying a long log
  costs no KMS call. Rotation = add a new wrapped key and make it current; old
  ids keep verifying until they are removed (retired).

Keys live in the process, never in the store, the log or an event.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Callable, Mapping, Optional

from control_plane.agent.adaptive.domain.integrity import KeyRing


class StaticKeyRing(KeyRing):
    def __init__(
        self,
        keys: Mapping[str, bytes],
        current: Optional[str] = None,
        *,
        revoked: frozenset[str] = frozenset(),
    ) -> None:
        if not keys:
            raise ValueError("a key ring needs at least one key")
        for key_id, secret in keys.items():
            if not key_id or len(secret) < 16:
                raise ValueError(f"key {key_id!r} is empty or shorter than 16 bytes")
        self._keys = dict(keys)
        self._current = current or sorted(self._keys)[-1]
        if self._current not in self._keys or self._current in revoked:
            raise ValueError("the current key is not in the ring or is revoked")
        self._revoked = revoked

    def current_key_id(self) -> str:
        return self._current

    def _subkey(self, key_id: str, purpose: str) -> bytes:
        secret = self._keys[key_id]
        return hmac.new(
            secret, b"adaptive-purpose:" + purpose.encode(), "sha256"
        ).digest()

    def sign(self, key_id: str, purpose: str, data: bytes) -> str:
        if key_id not in self._keys or key_id in self._revoked:
            raise KeyError(f"unknown or revoked key id {key_id!r}")
        return hmac.new(self._subkey(key_id, purpose), data, hashlib.sha256).hexdigest()

    def verify(self, key_id: str, purpose: str, data: bytes, mac: str) -> bool:
        if key_id not in self._keys or key_id in self._revoked:
            return False
        expected = hmac.new(
            self._subkey(key_id, purpose), data, hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(expected, mac if isinstance(mac, str) else "")

    def rotated(self, key_id: str, secret: bytes) -> "StaticKeyRing":
        """A ring that signs with the new key and still verifies the old ones."""
        return StaticKeyRing(
            {**self._keys, key_id: secret}, key_id, revoked=self._revoked
        )


class KmsKeyRing(StaticKeyRing):
    """``StaticKeyRing`` whose secrets are unwrapped by KMS at construction.

    ``wrapped`` maps key id to the base64 KMS ciphertext of the data key;
    ``decrypt`` takes the ciphertext bytes and returns the plaintext key."""

    def __init__(
        self,
        wrapped: Mapping[str, str],
        decrypt: Callable[[bytes], bytes],
        current: Optional[str] = None,
        *,
        revoked: frozenset[str] = frozenset(),
    ) -> None:
        keys = {
            key_id: decrypt(base64.b64decode(blob))
            for key_id, blob in wrapped.items()
            if key_id not in revoked
        }
        super().__init__(keys, current, revoked=revoked)


def kms_decryptor(region: str) -> Callable[[bytes], bytes]:
    """``decrypt`` for ``KmsKeyRing`` over boto3 (imported on first use)."""

    def decrypt(blob: bytes) -> bytes:
        import boto3

        client = boto3.client("kms", region_name=region)
        return client.decrypt(CiphertextBlob=blob)["Plaintext"]

    return decrypt


def keyring_from_json(
    keys_json: Optional[str],
    current: str = "",
    *,
    wrapped_json: Optional[str] = None,
    decrypt: Optional[Callable[[bytes], bytes]] = None,
    revoked: tuple[str, ...] = (),
) -> Optional[KeyRing]:
    """Build the ring the settings describe; ``None`` when none is configured.

    ``keys_json`` is ``{"id": "base64 secret"}`` (dev); ``wrapped_json`` is
    ``{"id": "base64 KMS ciphertext"}`` (production, needs ``decrypt``)."""
    gone = frozenset(revoked)
    if wrapped_json:
        if decrypt is None:
            raise ValueError("wrapped keys need a KMS decryptor")
        return KmsKeyRing(
            json.loads(wrapped_json), decrypt, current or None, revoked=gone
        )
    if keys_json:
        secrets = {
            key_id: base64.b64decode(value)
            for key_id, value in json.loads(keys_json).items()
            if key_id not in gone
        }
        return StaticKeyRing(secrets, current or None, revoked=gone)
    return None


__all__ = [
    "KmsKeyRing",
    "StaticKeyRing",
    "keyring_from_json",
    "kms_decryptor",
]
