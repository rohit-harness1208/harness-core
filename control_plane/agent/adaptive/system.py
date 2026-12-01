"""Default adapters for the small ports: real clock, uuid ids, deny-all
approver, in-memory approvals and artifacts, exact-value scrubber, no-op meter."""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any, Mapping

from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.ports import (
    Approval,
    ApprovalRequest,
    ApprovalStore,
    Approver,
    ArtifactRef,
    ArtifactStore,
    Claimed,
    Clock,
    IdGen,
    Meter,
    Scrubber,
)


class SystemClock(Clock):
    def now_ms(self) -> int:
        return int(time.time() * 1000)

    def monotonic_ms(self) -> int:
        return int(time.monotonic() * 1000)


class UuidIds(IdGen):
    def new_id(self) -> str:
        return uuid.uuid4().hex


class DenyAllApprover(Approver):
    """Phase 1: nothing risky is approved."""

    async def decide(self, request: ApprovalRequest) -> Approval:
        return Approval(
            approved=False,
            reason="approvals are not enabled yet, so risky capabilities are refused",
        )


def payload_hash(tool: str, args: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the call: what an approval is bound to."""
    return hashlib.sha256(
        canonical_json({"tool": tool, "args": args}).encode()
    ).hexdigest()


class InMemoryApprovalStore(ApprovalStore):
    """One approval per call id (so identical parallel calls get distinct
    approvals); the stored args are what runs; a claim works once; expiry reads
    the monotonic clock only."""

    def __init__(self, clock: Clock, ids: IdGen, ttl_ms: int = 300_000) -> None:
        self.clock = clock
        self.ids = ids
        self.ttl_ms = ttl_ms
        self._items: dict[str, dict[str, Any]] = {}

    async def request(self, call_id: str, tool: str, args: Mapping[str, Any]) -> str:
        approval_id = self.ids.new_id()
        self._items[approval_id] = {
            "call_id": call_id,
            "tool": tool,
            "args": dict(args),
            "hash": payload_hash(tool, args),
            "state": "pending",
            "expires": self.clock.monotonic_ms() + self.ttl_ms,
        }
        return approval_id

    async def resolve(self, approval_id: str, approved: bool, by: str) -> None:
        from control_plane.agent.adaptive.domain.policy import FORBIDDEN_APPROVERS

        item = self._items.get(approval_id)
        if item is None or item["state"] != "pending":
            raise KeyError(approval_id)
        if by in FORBIDDEN_APPROVERS or not by:
            raise PermissionError(f"{by!r} may not approve")
        if self.clock.monotonic_ms() > item["expires"]:
            item["state"] = "expired"
            raise TimeoutError(approval_id)
        item["state"] = "approved" if approved else "denied"

    async def claim(self, approval_id: str, expected_payload_hash: str) -> Claimed:
        item = self._items.get(approval_id)
        if item is None:
            return Claimed(False, approval_id, reason="unknown approval")
        if self.clock.monotonic_ms() > item["expires"]:
            item["state"] = "expired"
        if item["state"] != "approved":
            return Claimed(False, approval_id, reason=f"approval is {item['state']}")
        if item["hash"] != expected_payload_hash:
            return Claimed(
                False, approval_id, reason="payload does not match the approval"
            )
        item["state"] = "claimed"
        return Claimed(True, approval_id, args=item["args"])


class InMemoryArtifactStore(ArtifactStore):
    def __init__(self) -> None:
        self._blobs: dict[str, str] = {}

    async def put(self, text: str) -> ArtifactRef:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._blobs[digest] = text
        return ArtifactRef(digest, len(text))

    async def get(self, ref: ArtifactRef) -> str:
        return self._blobs[ref.sha256]

    async def find(self, prefix: str) -> ArtifactRef:
        found = [d for d in self._blobs if prefix and d.startswith(prefix)]
        if len(found) != 1:
            raise KeyError(prefix)
        return ArtifactRef(found[0], len(self._blobs[found[0]]))


class ExactValueScrubber(Scrubber):
    """Replaces each registered secret value (and nothing else) with a marker."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        self._secrets = tuple(s for s in secrets if len(s) >= 4)

    def scrub(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "[redacted]")
        return text


class NullMeter(Meter):
    def record(self, name: str, value: float, **tags: str) -> None:
        return None


__all__ = [
    "DenyAllApprover",
    "ExactValueScrubber",
    "InMemoryApprovalStore",
    "InMemoryArtifactStore",
    "NullMeter",
    "SystemClock",
    "UuidIds",
    "payload_hash",
]
