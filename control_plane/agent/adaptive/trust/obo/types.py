"""Types of the on-behalf-of layer (PRODUCT.md 5.3-b), ported from harness-next
``obo-types.ts``. Pure data: no I/O, no clock, no environment."""

from __future__ import annotations

import dataclasses
import enum
from typing import Any, Optional


class GrantState(str, enum.Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    NEEDS_RECONSENT = "needs_reconsent"
    REVOKED = "revoked"


class AuthMode(str, enum.Enum):
    """How the upstream credential for a rep is obtained.

    ``xaa`` (ID-JAG / Cross App Access) follows an IETF draft: implemented
    behind ``xaa_enabled`` and marked draft (see REAL-IDP.md). ``user_token``
    is custody of a per-user static token for systems that do not accept OAuth.
    """

    USER_OAUTH = "user_oauth"
    OBO_EXCHANGE = "obo_exchange"
    XAA = "xaa"
    USER_TOKEN = "user_token"


class OboError(Exception):
    """A refusal with a stable ``code``. There is never a fallback identity."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message or code


class AttenuationError(OboError):
    def __init__(self, message: str) -> None:
        super().__init__("attenuation", message)


@dataclasses.dataclass(frozen=True)
class OboPrincipal:
    tenant: str
    user: str


@dataclasses.dataclass(frozen=True)
class OboActor:
    """The acting agent. Only the top-level ``agent`` is authoritative; the
    ``chain`` (workers below it) is informational."""

    agent: str
    run_id: Optional[str] = None
    chain: tuple[str, ...] = ()

    def extended(self, worker: str) -> OboActor:
        chain = self.chain or (self.agent,)
        return OboActor(self.agent, self.run_id, (*chain, worker))


@dataclasses.dataclass(frozen=True)
class GrantLimits:
    scopes: frozenset[str]
    #: exact hosts (``name`` or ``name:port``) or ``*.example.com`` suffixes
    hosts: frozenset[str]
    #: upper-case HTTP methods
    methods: frozenset[str]
    #: calls this grant (and, when charged, its ancestors) may authorise
    budget: int
    #: epoch milliseconds
    expires_at_ms: int
    #: further delegation levels allowed below this grant (0 = may not delegate)
    max_depth: int = 0


@dataclasses.dataclass
class Grant:
    id: str
    principal: OboPrincipal
    actor: OboActor
    connector: str
    mode: AuthMode
    limits: GrantLimits
    created_ms: int
    parent_id: Optional[str] = None
    depth: int = 0
    state: GrantState = GrantState.ACTIVE
    state_reason: str = ""
    used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "tenant": self.principal.tenant,
            "user": self.principal.user,
            "actor": dataclasses.asdict(self.actor),
            "connector": self.connector,
            "mode": self.mode.value,
            "state": self.state.value,
            "state_reason": self.state_reason,
            "used": self.used,
            "created_ms": self.created_ms,
            "limits": {
                "scopes": sorted(self.limits.scopes),
                "hosts": sorted(self.limits.hosts),
                "methods": sorted(self.limits.methods),
                "budget": self.limits.budget,
                "expires_at_ms": self.limits.expires_at_ms,
                "max_depth": self.limits.max_depth,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Grant:
        lim = raw["limits"]
        actor = raw["actor"]
        return cls(
            id=raw["id"],
            principal=OboPrincipal(raw["tenant"], raw["user"]),
            actor=OboActor(
                actor["agent"], actor.get("run_id"), tuple(actor.get("chain", ()))
            ),
            connector=raw["connector"],
            mode=AuthMode(raw["mode"]),
            limits=GrantLimits(
                frozenset(lim["scopes"]),
                frozenset(lim["hosts"]),
                frozenset(lim["methods"]),
                lim["budget"],
                lim["expires_at_ms"],
                lim["max_depth"],
            ),
            created_ms=raw["created_ms"],
            parent_id=raw.get("parent_id"),
            depth=raw.get("depth", 0),
            state=GrantState(raw["state"]),
            state_reason=raw.get("state_reason", ""),
            used=raw.get("used", 0),
        )


@dataclasses.dataclass(frozen=True)
class GrantChange:
    grant_id: str
    connector: str
    principal: OboPrincipal
    before: GrantState
    after: GrantState
    reason: str
    cascade_from: Optional[str] = None
    root: bool = True


@dataclasses.dataclass(frozen=True)
class OboCall:
    """One upstream call to authorise. ``body`` is hashed, never stored."""

    method: str
    url: str
    body: Any = None
    scopes: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class OboAuditRecord:
    """Both principals, auth mode, grant, payload hash and outcome class.
    Never a token."""

    ts_ms: int
    phase: str  # intent | result | grant | custody
    call_id: str
    tenant: str
    principal: str
    actor: str
    connector: str
    grant_id: str
    mode: str = ""
    method: str = ""
    host: str = ""
    payload_hash: str = ""
    capability_jti: str = ""
    outcome: str = ""
    code: str = ""
    detail: str = ""


__all__ = [
    "AttenuationError",
    "AuthMode",
    "Grant",
    "GrantChange",
    "GrantLimits",
    "GrantState",
    "OboActor",
    "OboAuditRecord",
    "OboCall",
    "OboError",
    "OboPrincipal",
]
