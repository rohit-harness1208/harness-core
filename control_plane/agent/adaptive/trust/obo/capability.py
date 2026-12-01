"""The capability token: the only credential the agent or sandbox may hold.

1 to 5 minutes, sender-constrained (``cnf.jkt`` is the holder's DPoP key),
``sub`` = the rep, ``act`` = the agent and run, authorization details (RFC 9396)
with the payload hash, and the delegation depth. It carries no upstream secret
and grants nothing by itself: the broker authorises from its grant table and
the upstream tokens never leave broker memory (PRODUCT.md 5.3-b). Ported from
harness-next ``obo-capability.ts``.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Optional

from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.trust.obo.dpop import (
    DpopSigner,
    normalize_htu,
)
from control_plane.agent.adaptive.trust.obo.jose import (
    decode,
    sha256_hex,
    sign_hs256,
    verify_hs256,
)
from control_plane.agent.adaptive.trust.obo.types import OboCall

MIN_TTL_S = 60
MAX_TTL_S = 300
RAR_TYPE = "connector_call"


def body_text(body: Any) -> str:
    if body is None:
        return ""
    return body if isinstance(body, str) else canonical_json(body)


def payload_hash(call: OboCall) -> str:
    """Binds method, URL (with query) and body. A JSON array, so field
    boundaries cannot be forged."""
    url = normalize_htu(call.url)
    query = call.url.split("?", 1)[1].split("#")[0] if "?" in call.url else ""
    target = url + (f"?{query}" if query else "")
    return sha256_hex(
        json.dumps([call.method.upper(), target, sha256_hex(body_text(call.body))])
    )


@dataclasses.dataclass(frozen=True)
class CapabilityClaims:
    sub: str
    tenant: str
    act: dict[str, Any]
    grant: str
    aud: str
    authorization_details: tuple[dict[str, Any], ...]
    jkt: str
    depth: int
    iat: int
    exp: int
    jti: str
    ph: str = ""

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "iss": "harness-broker",
            "sub": self.sub,
            "tenant": self.tenant,
            "act": self.act,
            "grant": self.grant,
            "aud": self.aud,
            "authorization_details": list(self.authorization_details),
            "cnf": {"jkt": self.jkt},
            "depth": self.depth,
            "iat": self.iat,
            "exp": self.exp,
            "jti": self.jti,
        }
        if self.ph:
            out["ph"] = self.ph
        return out


def sign_capability(secret: bytes, claims: CapabilityClaims) -> str:
    return sign_hs256(secret, {"typ": "cap+jwt"}, claims.to_json())


def verify_capability(secret: bytes, token: str) -> Optional[CapabilityClaims]:
    if not verify_hs256(token, secret):
        return None
    decoded = decode(token)
    if decoded is None:
        return None
    _, c = decoded
    try:
        return CapabilityClaims(
            sub=c["sub"],
            tenant=c["tenant"],
            act=c["act"],
            grant=c["grant"],
            aud=c["aud"],
            authorization_details=tuple(c.get("authorization_details", ())),
            jkt=c["cnf"]["jkt"],
            depth=int(c["depth"]),
            iat=int(c["iat"]),
            exp=int(c["exp"]),
            jti=c["jti"],
            ph=c.get("ph", ""),
        )
    except (KeyError, TypeError, ValueError):
        return None


class CapabilityHolder:
    """The holder side (agent runtime or sandbox): a key pair and proofs of
    possession bound to one capability token and one request."""

    def __init__(self, signer: Optional[DpopSigner] = None) -> None:
        self.signer = signer or DpopSigner()
        self.jkt = self.signer.jkt

    def proof(self, token: str, method: str, url: str, now_s: float) -> str:
        return self.signer.proof(method, url, now_s=now_s, access_token=token)


__all__ = [
    "CapabilityClaims",
    "CapabilityHolder",
    "MAX_TTL_S",
    "MIN_TTL_S",
    "RAR_TYPE",
    "body_text",
    "payload_hash",
    "sign_capability",
    "verify_capability",
]
