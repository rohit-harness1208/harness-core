"""DPoP (RFC 9449): the client signer and the server-side proof verifier.

- ``htu`` is the request URI without query and fragment, scheme and host
  lower-cased, default port dropped (RFC 9449 4.2, RFC 3986 6.2.3).
- ``ath`` (base64url SHA-256 of the access token) accompanies a proof that
  travels with an access token.
- A server-provided nonce is remembered per origin and used on the retry.
- ``verify_proof`` is shared by the local IdP, protected resources and the
  broker's capability check. Replay (``jti``) is a separate ``ReplayCache``
  because the caller decides how long to remember.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import Mapping, Optional
from urllib.parse import urlsplit

from control_plane.agent.adaptive.trust.obo.jose import (
    SigningKey,
    decode,
    sha256_b64u,
    sign_es256,
    thumbprint,
    verify_es256,
)

DEFAULT_SKEW_S = 60


def normalize_htu(url: str) -> str:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    default = {"http": 80, "https": 443}.get(scheme)
    netloc = host if port is None or port == default else f"{host}:{port}"
    return f"{scheme}://{netloc}{parts.path or '/'}"


def origin_of(url: str) -> str:
    parts = urlsplit(normalize_htu(url))
    return f"{parts.scheme}://{parts.netloc}"


def access_token_hash(token: str) -> str:
    return sha256_b64u(token)


class DpopSigner:
    """Holds one proof-of-possession key and builds proofs with it."""

    def __init__(self, key: Optional[SigningKey] = None) -> None:
        self.key = key or SigningKey()
        self.jkt = self.key.jkt
        self._nonces: dict[str, str] = {}

    @property
    def public_jwk(self) -> dict[str, str]:
        return dict(self.key.jwk)

    def nonce_for(self, url: str) -> Optional[str]:
        return self._nonces.get(origin_of(url))

    def remember_nonce(self, url: str, nonce: Optional[str]) -> None:
        if nonce:
            self._nonces[origin_of(url)] = nonce

    def proof(
        self,
        method: str,
        url: str,
        *,
        now_s: float,
        access_token: Optional[str] = None,
        nonce: Optional[str] = None,
        jti: Optional[str] = None,
    ) -> str:
        claims: dict[str, object] = {
            "jti": jti or uuid.uuid4().hex,
            "htm": method.upper(),
            "htu": normalize_htu(url),
            "iat": int(now_s),
        }
        use_nonce = nonce or self.nonce_for(url)
        if use_nonce:
            claims["nonce"] = use_nonce
        if access_token:
            claims["ath"] = access_token_hash(access_token)
        header = {"typ": "dpop+jwt", "jwk": self.public_jwk}
        return sign_es256(self.key, header, claims)


@dataclasses.dataclass(frozen=True)
class ProofResult:
    ok: bool
    why: str = ""
    jti: str = ""
    iat: int = 0
    jkt: str = ""
    nonce: str = ""


def verify_proof(
    proof: str,
    *,
    method: str,
    url: str,
    now_s: float,
    access_token: Optional[str] = None,
    expected_jkt: Optional[str] = None,
    skew_s: int = DEFAULT_SKEW_S,
) -> ProofResult:
    """Check signature, key binding, request binding, ``ath`` and freshness."""
    decoded = decode(proof)
    if decoded is None:
        return ProofResult(False, "malformed")
    header, claims = decoded
    jwk = header.get("jwk")
    if header.get("typ") != "dpop+jwt" or header.get("alg") != "ES256":
        return ProofResult(False, "header")
    if not isinstance(jwk, Mapping):
        return ProofResult(False, "header")
    try:
        jkt = thumbprint(jwk)
    except KeyError:
        return ProofResult(False, "header")
    if "d" in jwk or not verify_es256(proof, jwk):
        return ProofResult(False, "signature")
    if expected_jkt is not None and jkt != expected_jkt:
        return ProofResult(False, "key does not match the token")
    if claims.get("htm") != method.upper():
        return ProofResult(False, "request mismatch (htm)")
    if claims.get("htu") != normalize_htu(url):
        return ProofResult(False, "request mismatch (htu)")
    if access_token is not None and claims.get("ath") != access_token_hash(
        access_token
    ):
        return ProofResult(False, "ath mismatch")
    iat = claims.get("iat")
    if not isinstance(iat, (int, float)) or abs(now_s - iat) > skew_s:
        return ProofResult(False, "stale")
    jti = claims.get("jti")
    if not isinstance(jti, str) or not jti:
        return ProofResult(False, "jti")
    nonce = claims.get("nonce")
    return ProofResult(
        True,
        jti=jti,
        iat=int(iat),
        jkt=jkt,
        nonce=nonce if isinstance(nonce, str) else "",
    )


class ReplayCache:
    """Remembers proof ``jti`` values for ``ttl_s`` (the freshness window plus
    skew, so a proof can not be replayed while it would still verify)."""

    def __init__(self, ttl_s: int = 2 * DEFAULT_SKEW_S + 5) -> None:
        self.ttl_s = ttl_s
        self._seen: dict[str, float] = {}

    def check_and_add(self, jti: str, now_s: float) -> bool:
        """True when new; False when this jti was already used."""
        for key, at in list(self._seen.items()):
            if now_s - at > self.ttl_s:
                del self._seen[key]
        if jti in self._seen:
            return False
        self._seen[jti] = now_s
        return True


__all__ = [
    "DEFAULT_SKEW_S",
    "DpopSigner",
    "ProofResult",
    "ReplayCache",
    "access_token_hash",
    "normalize_htu",
    "origin_of",
    "verify_proof",
]
