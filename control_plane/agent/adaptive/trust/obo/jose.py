"""Minimal JOSE for the OBO code: compact JWS with ES256 (ECDSA P-256, raw
r||s signatures) and HS256 (the broker's own capability tokens).

Ported from harness-next ``obo-jose.ts``. Only the algorithms the OBO code uses
are accepted on verify (an allowlist, never the token's own ``alg``): ``none``
and any key-confusion attempt fail closed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any, Mapping, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
)

Jwk = dict[str, str]
_COORD = 32


def b64u(data: bytes | str) -> str:
    raw = data.encode() if isinstance(data, str) else data
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sha256_b64u(value: str | bytes) -> str:
    raw = value.encode() if isinstance(value, str) else value
    return b64u(hashlib.sha256(raw).digest())


def sha256_hex(value: str | bytes) -> str:
    raw = value.encode() if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


class SigningKey:
    """An EC P-256 key pair; the private half never leaves this object."""

    def __init__(self, private: Optional[ec.EllipticCurvePrivateKey] = None) -> None:
        self._private = private or ec.generate_private_key(ec.SECP256R1())
        numbers = self._private.public_key().public_numbers()
        self.jwk: Jwk = {
            "kty": "EC",
            "crv": "P-256",
            "x": b64u(numbers.x.to_bytes(_COORD, "big")),
            "y": b64u(numbers.y.to_bytes(_COORD, "big")),
        }
        self.jkt = thumbprint(self.jwk)

    @property
    def public_jwk(self) -> Jwk:
        """With ``kid``/``alg``/``use`` for a JWKS document."""
        return {**self.jwk, "kid": self.jkt, "alg": "ES256", "use": "sig"}

    def sign(self, data: bytes) -> bytes:
        der = self._private.sign(data, ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der)
        return r.to_bytes(_COORD, "big") + s.to_bytes(_COORD, "big")


def thumbprint(jwk: Mapping[str, str]) -> str:
    """RFC 7638 thumbprint of an EC public JWK."""
    members = {k: jwk[k] for k in ("crv", "kty", "x", "y")}
    return sha256_b64u(json.dumps(members, separators=(",", ":"), sort_keys=True))


def public_key(jwk: Mapping[str, str]) -> ec.EllipticCurvePublicKey:
    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256" or "d" in jwk:
        raise ValueError("unsupported or private jwk")
    numbers = ec.EllipticCurvePublicNumbers(
        int.from_bytes(b64u_decode(jwk["x"]), "big"),
        int.from_bytes(b64u_decode(jwk["y"]), "big"),
        ec.SECP256R1(),
    )
    return numbers.public_key()


def sign_es256(
    key: SigningKey, header: Mapping[str, Any], claims: Mapping[str, Any]
) -> str:
    head = b64u(_json({"alg": "ES256", **header}))
    body = b64u(_json(claims))
    signature = key.sign(f"{head}.{body}".encode())
    return f"{head}.{body}.{b64u(signature)}"


def sign_hs256(
    secret: bytes, header: Mapping[str, Any], claims: Mapping[str, Any]
) -> str:
    head = b64u(_json({"alg": "HS256", **header}))
    body = b64u(_json(claims))
    mac = hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{b64u(mac)}"


def decode(token: str) -> Optional[tuple[dict[str, Any], dict[str, Any]]]:
    """Header and claims WITHOUT verifying anything (callers verify next)."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        header = json.loads(b64u_decode(parts[0]))
        claims = json.loads(b64u_decode(parts[1]))
    except (ValueError, TypeError):
        return None
    if not isinstance(header, dict) or not isinstance(claims, dict):
        return None
    return header, claims


def verify_es256(token: str, jwk: Mapping[str, str]) -> bool:
    parts = token.split(".")
    if len(parts) != 3:
        return False
    try:
        header = json.loads(b64u_decode(parts[0]))
        if header.get("alg") != "ES256":
            return False
        raw = b64u_decode(parts[2])
        if len(raw) != 2 * _COORD:
            return False
        der = encode_dss_signature(
            int.from_bytes(raw[:_COORD], "big"), int.from_bytes(raw[_COORD:], "big")
        )
        public_key(jwk).verify(
            der, f"{parts[0]}.{parts[1]}".encode(), ec.ECDSA(hashes.SHA256())
        )
        return True
    except (InvalidSignature, ValueError, TypeError, KeyError, AttributeError):
        return False


def verify_hs256(token: str, secret: bytes) -> bool:
    parts = token.split(".")
    if len(parts) != 3:
        return False
    try:
        header = json.loads(b64u_decode(parts[0]))
        if header.get("alg") != "HS256":
            return False
        mac = hmac.new(secret, f"{parts[0]}.{parts[1]}".encode(), hashlib.sha256)
        return hmac.compare_digest(mac.digest(), b64u_decode(parts[2]))
    except (ValueError, TypeError, AttributeError):
        return False


__all__ = [
    "Jwk",
    "SigningKey",
    "b64u",
    "b64u_decode",
    "decode",
    "public_key",
    "sha256_b64u",
    "sha256_hex",
    "sign_es256",
    "sign_hs256",
    "thumbprint",
    "verify_es256",
    "verify_hs256",
]
