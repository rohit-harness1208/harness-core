"""Approvals: the ledger the gate reads, the desk the forge uses, and the
service a person's decision goes through.

How a risky tool becomes active (nothing here can be done by the agent):

1. The agent creates a tool with ``io.mediated`` (and friends). The gate reads
   the ledger (``LedgerApprover``): no approval for this exact hash yet, so the
   verdict is *pending*, not a refusal. The declared tests still run (against
   fixtures; no network) and the version waits in ``pending_approval``.
2. ``ApprovalService.open`` (via the forge) records an
   ``adaptive_approval_request`` event and a bound ``ApprovalRecord``.
3. A person resolves it through the API (``resolve``): the record enforces the
   rules (not the agent, not the author, a distinct second approver for a
   write-class tool, expiry on the monotonic clock, single use). Each approval
   is a ``tool_approval`` event in the log; when the last role is in, the
   version moves ``pending_approval -> tested -> active`` (the old active one
   is deprecated) in one atomic append.
4. At call time the executor asks the ledger again for the executing version's
   hash, so a version that was never approved can not run even if it were
   somehow active.

An edit never inherits an approval: a new version has a new hash, so it needs
its own. Older pending versions of the same tool are cancelled when a newer one
is submitted.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any, Optional

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalExpired,
    ApprovalRecord,
    ApprovalState,
    check_approver,
    required_roles,
    same_person,
)
from control_plane.agent.adaptive.domain.durable import next_approval_step
from control_plane.agent.adaptive.domain.errors import (
    ApprovalConflict,
    ConcurrencyConflict,
    NotPermitted,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.events import (
    Actor,
    AdaptiveApprovalRequest,
    ApprovalResolved,
    Event,
    ToolApproval,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.integrity import (
    PURPOSE_APPROVAL,
    approval_mac_input,
)
from control_plane.agent.adaptive.domain.review import build_review
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion, VersionStatus
from control_plane.agent.adaptive.ports import (
    Approval,
    ApprovalRequest,
    Approver,
    Clock,
    IdGen,
    ToolStore,
)
from control_plane.agent.adaptive.trust.ports import ToolApprovalStore

DEFAULT_TTL_MS = 24 * 3600 * 1000


class InMemoryToolApprovalStore(ToolApprovalStore):
    def __init__(self) -> None:
        self._records: dict[str, ApprovalRecord] = {}

    async def put(self, record: ApprovalRecord, by: str = "") -> None:
        held = self._records.get(record.approval_id)
        if held is not None:
            next_approval_step(held, record, by)  # same single-use rule as the db
        self._records[record.approval_id] = record

    def pending_all(self) -> list[ApprovalRecord]:
        return [r for r in self._records.values() if r.pending]

    def approved_all(self) -> list[ApprovalRecord]:
        return [r for r in self._records.values() if r.state is ApprovalState.APPROVED]

    async def get(self, approval_id: str) -> Optional[ApprovalRecord]:
        return self._records.get(approval_id)

    async def for_version(
        self, tenant: str, tool: str, version_hash: str
    ) -> list[ApprovalRecord]:
        return [
            r
            for r in self._records.values()
            if r.tenant == tenant and r.tool == tool and r.hash == version_hash
        ]

    async def pending(self, tenant: str) -> list[ApprovalRecord]:
        return sorted(
            (
                r
                for r in self._records.values()
                if r.tenant == tenant and r.state is ApprovalState.PENDING
            ),
            key=lambda r: r.created_ms,
        )


async def approvers_of(
    store: ToolStore, scope: Scope, tool: str, version_hash: str
) -> tuple[tuple[str, str], ...]:
    """``(role, who)`` of every approval of exactly this hash in ``scope``'s log."""
    found: list[tuple[str, str]] = []
    for envelope in await store.read_log(scope):
        if envelope.type != ToolApproval.TYPE:
            continue
        body = envelope.body
        assert isinstance(body, ToolApproval)
        if body.tool == tool and body.hash == version_hash:
            if not proof_valid(store, scope, body):
                continue  # not minted by the approval service: counts for nothing
            found.append((body.role, body.approver))
    return tuple(found)


def approval_proof(store: ToolStore, scope: Scope, body: ToolApproval) -> str:
    """The proof the approval service stamps on an approval (empty without a
    key ring). Its key purpose differs from the event seal's."""
    keys = store.keys
    if keys is None:
        return ""
    return (
        keys.sign(
            keys.current_key_id(),
            PURPOSE_APPROVAL,
            approval_mac_input(
                scope.tenant_id,
                scope.user_id or "",
                body.tool,
                body.hash,
                body.approver,
                body.role,
            ),
        )
        + "@"
        + keys.current_key_id()
    )


def proof_valid(store: ToolStore, scope: Scope, body: ToolApproval) -> bool:
    """With a key ring an approval counts only with a valid proof (a writer of
    the store can not make one); without one, legacy behaviour."""
    keys = store.keys
    if keys is None:
        return True
    mac, _, key_id = body.proof.rpartition("@")
    if not mac or not key_id:
        return False
    return keys.verify(
        key_id,
        PURPOSE_APPROVAL,
        approval_mac_input(
            scope.tenant_id,
            scope.user_id or "",
            body.tool,
            body.hash,
            body.approver,
            body.role,
        ),
        mac,
    )


async def is_approved(store: ToolStore, scope: Scope, version: ToolVersion) -> bool:
    """True when every role the version's capabilities need has approved this
    exact hash, by distinct people who are not the agent."""
    roles = required_roles(version.capabilities)
    given = await approvers_of(store, scope, version.name, version.hash)
    people = {who for _, who in given}
    return {role for role, _ in given} >= set(roles) and len(people) >= len(roles)


class LedgerApprover(Approver):
    """The gate's ``Approver``: approved when the ledger says so, otherwise
    *pending* (a person can still approve). Never approves by itself."""

    def __init__(self, store: ToolStore) -> None:
        self.store = store

    async def decide(self, request: ApprovalRequest) -> Approval:
        roles = required_roles(request.capabilities)
        given = await approvers_of(
            self.store, request.scope, request.tool, request.version_hash
        )
        if {role for role, _ in given} >= set(roles) and len(
            {w for _, w in given}
        ) >= len(roles):
            return Approval(True, approver="+".join(sorted({w for _, w in given})))
        return Approval(
            False,
            pending=True,
            reason=f"approval of hash {request.version_hash[:12]} by {len(roles)} "
            f"person(s) is required ({', '.join(roles)})",
        )


class ApprovalService:
    """Opens approval requests for the forge and resolves them for a person."""

    def __init__(
        self,
        *,
        store: ToolStore,
        approvals: ToolApprovalStore,
        clock: Clock,
        ids: IdGen,
        ttl_ms: int = DEFAULT_TTL_MS,
    ) -> None:
        self.store = store
        self.approvals = approvals
        self.clock = clock
        self.ids = ids
        self.ttl_ms = ttl_ms
        self._lock = asyncio.Lock()

    # ---------- the forge's side ----------

    async def open(
        self, scope: Scope, version: ToolVersion, run_id: Optional[str]
    ) -> ApprovalRecord:
        """A pending record for exactly this version: the live one if there is
        one, else a new one (and its event)."""
        for attempt in range(3):
            try:
                return await self._open_once(scope, version, run_id)
            except ApprovalConflict:  # another process opened it first: reuse it
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    async def _open_once(
        self, scope: Scope, version: ToolVersion, run_id: Optional[str]
    ) -> ApprovalRecord:
        async with self._lock:
            now = self.clock.monotonic_ms()
            for record in await self.approvals.for_version(
                scope.tenant_id, version.name, version.hash
            ):
                if record.pending and record.author == scope.user_id:
                    if not record.expired(now):
                        return record
                    await self.approvals.put(record.expire(), by="system")
            io = version.io
            record = ApprovalRecord(
                approval_id=self.ids.new_id(),
                tenant=scope.tenant_id,
                author=scope.user_id or "",
                tool=version.name,
                version=version.number,
                hash=version.hash,
                capabilities=version.capabilities,
                hosts=io.hosts,
                credential=io.credential,
                roles=required_roles(version.capabilities),
                expires_at_ms=now + self.ttl_ms,
                created_ms=self.clock.now_ms(),
                run_id=run_id or "",
            )
            await self.approvals.put(record)
            await self.store.append(
                scope,
                [
                    Event(
                        self.ids.new_id(),
                        AdaptiveApprovalRequest(
                            approval_id=record.approval_id,
                            tool=record.tool,
                            version=record.version,
                            hash=record.hash,
                            capabilities=record.capabilities,
                            roles=record.roles,
                            hosts=record.hosts,
                            credential=record.credential,
                            author=record.author,
                            expires_in_ms=self.ttl_ms,
                        ),
                    )
                ],
                actor=Actor("adaptive", run_id),
            )
            return record

    async def cancel(self, scope: Scope, tool: str, version_hash: str) -> None:
        async with self._lock:
            for record in await self.approvals.for_version(
                scope.tenant_id, tool, version_hash
            ):
                if record.pending:
                    await self.approvals.put(record.cancel(), by="system")

    async def sweep_expired(self) -> int:
        """Mark every pending record past its expiry as expired (and say so in
        the tool log). Expiry is also checked on every read; this settles the
        stored state so an expired request stops holding its slot."""
        now = self.clock.monotonic_ms()
        done = 0
        pending = await asyncio.to_thread(self.approvals.pending_all)
        for record in pending:
            if not record.expired(now):
                continue
            async with self._lock:
                try:
                    await self.approvals.put(record.expire(), by="system")
                except ApprovalConflict:
                    continue  # someone settled it meanwhile
                scope = Scope(record.tenant, record.author or None)
                await self._append(
                    scope,
                    "system",
                    [self._resolved(record, "expired", "system", "expired")],
                )
            done += 1
        return done

    # ---------- a person's side ----------

    async def pending(self, tenant: str) -> list[ApprovalRecord]:
        now = self.clock.monotonic_ms()
        return [r for r in await self.approvals.pending(tenant) if not r.expired(now)]

    async def describe(self, tenant: str, approval_id: str) -> ApprovalRecord:
        record = await self.approvals.get(approval_id)
        if record is None or record.tenant != tenant:
            raise ToolNotFound(f"no approval {approval_id!r}")
        return record

    async def review(self, tenant: str, approval_id: str) -> dict[str, Any]:
        """Everything an approver must read before deciding, taken from the
        stored version the approval is bound to (never from the agent's text):
        the code, the declared operations and fixtures, the tests and the
        hash. Empty when the version is gone or no longer matches."""
        record = await self.describe(tenant, approval_id)
        scope = Scope(record.tenant, record.author or None)
        tool = (await self.store.load(scope)).records.get(record.tool)
        if tool is None:
            return {}
        entry = tool.entry(record.version)
        if entry.version.hash != record.hash:
            return {}
        return entry.version.to_dict()

    async def review_surface(
        self, tenant: str, approval_id: str, viewer: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        """The approver-facing payload (``domain.review``): everything a
        frontend needs to render this approval, on the server's clocks."""
        record = await self.describe(tenant, approval_id)
        return await self._surface(record, viewer)

    async def pending_surfaces(
        self, tenant: str, viewer: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        return [await self._surface(r, viewer) for r in await self.pending(tenant)]

    async def _surface(
        self, record: ApprovalRecord, viewer: tuple[str, ...]
    ) -> dict[str, Any]:
        scope = Scope(record.tenant, record.author or None)
        tool = (await self.store.load(scope)).records.get(record.tool)
        return build_review(
            record,
            tool,
            now_monotonic_ms=self.clock.monotonic_ms(),
            now_wall_ms=self.clock.now_ms(),
            viewer=viewer,
        )

    async def resolve(
        self,
        approval_id: str,
        *,
        approve: bool,
        by: str,
        tenant: str,
        aliases: tuple[str, ...] = (),
        reason: str = "",
    ) -> dict[str, Any]:
        """Apply a person's decision. ``aliases`` are the other ids the same
        person is known by (so an author can not approve under another id).

        With a durable store another process can resolve the same approval
        first: the store refuses the loser (``ApprovalConflict``), who reads
        the record again and is then judged on what is stored (already
        resolved, or the second approver of a write)."""
        for attempt in range(4):
            try:
                return await self._resolve_once(
                    approval_id,
                    approve=approve,
                    by=by,
                    tenant=tenant,
                    aliases=aliases,
                    reason=reason,
                )
            except ApprovalConflict:
                if attempt == 3:
                    raise
        raise AssertionError("unreachable")

    async def _resolve_once(
        self,
        approval_id: str,
        *,
        approve: bool,
        by: str,
        tenant: str,
        aliases: tuple[str, ...],
        reason: str,
    ) -> dict[str, Any]:
        async with self._lock:
            record = await self.describe(tenant, approval_id)
            scope = Scope(record.tenant, record.author or None)
            for identity in (by, *aliases):
                check_approver(identity, record.author)
                # the same person under another id is still one approver
                if approve and any(
                    same_person(identity, prior) for _, prior in record.approvals
                ):
                    raise NotPermitted(
                        "this person already approved; a second, different "
                        "approver is required"
                    )
            now = self.clock.monotonic_ms()
            try:
                updated = record.approve(by, now) if approve else record.deny(by, now)
            except ApprovalExpired as expired:
                await self.approvals.put(expired.record, by="system")
                await self._append(
                    scope,
                    by,
                    [self._resolved(record, "expired", by, "expired")],
                )
                raise
            step = str(len(updated.approvals)) if approve else "denied"
            events = [
                self._resolved(updated, self._decision(approve, updated), by, step)
            ]
            if approve:
                role = record.next_role
                events.append(
                    self._granted(
                        scope, record, by, role, f"{record.approval_id}:approval:{step}"
                    )
                )
            expected: Optional[int] = None
            if approve and updated.state is ApprovalState.APPROVED:
                try:
                    extra, expected = await self._activation(scope, updated, by)
                except NotPermitted:
                    await self.approvals.put(
                        record.cancel(), by="system"
                    )  # stale: nothing to approve
                    raise
                events += extra
            await self.approvals.put(updated, by=by)
            if not approve:
                await self._append(scope, by, events)
                await self._reject(scope, updated, by, reason or "denied")
                return self._view(updated)
            await self._append(scope, by, events, expected=expected)
            return self._view(updated)

    async def heal(self, record: ApprovalRecord) -> bool:
        """Finish what a crash left between storing a decision and appending
        its events to the tool log (the decision is stored first, the log
        second, so a crash leaves the log behind, never ahead). Idempotent:
        event ids are derived from the approval id. True when it appended."""
        if record.state not in (ApprovalState.PENDING, ApprovalState.APPROVED):
            return False
        scope = Scope(record.tenant, record.author or None)
        given = set(await approvers_of(self.store, scope, record.tool, record.hash))
        missing = [(i + 1, a) for i, a in enumerate(record.approvals) if a not in given]
        if not missing:
            return False
        events: list[Event] = []
        for index, (role, who) in missing:
            events.append(
                self._resolved(
                    record,
                    "approved" if index == len(record.roles) else "approved_step",
                    who,
                    str(index),
                )
            )
            events.append(
                self._granted(
                    scope, record, who, role, f"{record.approval_id}:approval:{index}"
                )
            )
        expected: Optional[int] = None
        if record.state is ApprovalState.APPROVED:
            try:
                extra, expected = await self._activation(
                    scope, record, record.approvals[-1][1]
                )
            except (NotPermitted, ToolNotFound):
                return False  # the version moved on; nothing to finish
            events += extra
        await self._append(scope, "system", events, expected=expected)
        return True

    # ---------- internals ----------

    def _granted(
        self, scope: Scope, record: ApprovalRecord, who: str, role: str, event_id: str
    ) -> Event:
        """The approval event for ``who`` (deterministic id: re-appending after a
        crash is idempotent), carrying its proof when a key ring is set."""
        granted = ToolApproval(
            tool=record.tool, hash=record.hash, approver=who, role=role
        )
        granted = dataclasses.replace(
            granted, proof=approval_proof(self.store, scope, granted)
        )
        return Event(event_id, granted)

    @staticmethod
    def _decision(approve: bool, record: ApprovalRecord) -> str:
        if not approve:
            return "denied"
        return "approved" if record.state is ApprovalState.APPROVED else "approved_step"

    def _resolved(
        self, record: ApprovalRecord, decision: str, by: str, step: str
    ) -> Event:
        # deterministic ids: re-appending after a crash is idempotent
        return Event(
            f"{record.approval_id}:resolved:{step}",
            ApprovalResolved(
                approval_id=record.approval_id,
                payload_hash=record.hash,
                decision=decision,
                by=by,
            ),
        )

    async def _append(
        self,
        scope: Scope,
        by: str,
        events: list[Event],
        expected: Optional[int] = None,
    ) -> None:
        await self.store.append(
            scope,
            events,
            actor=Actor(f"approver:{by}"),
            expected_catalog_version=expected,
        )

    async def _entry(self, scope: Scope, record: ApprovalRecord):
        snapshot = await self.store.load(scope)
        tool = snapshot.records.get(record.tool)
        if tool is None:
            raise ToolNotFound(f"tool {record.tool!r} no longer exists")
        entry = tool.entry(record.version)
        if (
            entry.version.hash != record.hash
            or entry.status is not VersionStatus.PENDING
        ):
            raise NotPermitted(
                f"{record.tool!r} v{record.version} is no longer waiting for this "
                "approval (it was changed or resolved)",
                hint="the agent must submit the current version again",
            )
        return snapshot, tool, entry

    def _vevent(
        self, entry_version: ToolVersion, state: VersionStatus, by: str, reason: str
    ) -> Event:
        return Event(
            self.ids.new_id(),
            ToolVersionEvent(
                tool=entry_version.name,
                version=entry_version.number,
                hash=entry_version.hash,
                state=state.value,
                by=by,
                base_hash=entry_version.parent_hash,
                reason=reason,
            ),
        )

    async def _activation(
        self, scope: Scope, record: ApprovalRecord, by: str
    ) -> tuple[list[Event], int]:
        """The events that make the approved version serve (appended together
        with the approval events, so approval and activation are one step)."""
        snapshot, tool, entry = await self._entry(scope, record)
        who = "+".join(w for _, w in record.approvals)
        events = [
            self._vevent(entry.version, VersionStatus.TESTED, by, f"approved by {who}")
        ]
        old = tool.active
        if old is not None:
            events.append(
                self._vevent(
                    old,
                    VersionStatus.DEPRECATED,
                    by,
                    f"replaced by v{entry.version.number}",
                )
            )
        events.append(
            self._vevent(entry.version, VersionStatus.ACTIVE, by, f"approved by {who}")
        )
        return events, snapshot.catalog_version

    async def _reject(
        self, scope: Scope, record: ApprovalRecord, by: str, reason: str
    ) -> None:
        for _ in range(2):
            try:
                snapshot, _, entry = await self._entry(scope, record)
                await self._append(
                    scope,
                    by,
                    [self._vevent(entry.version, VersionStatus.REJECTED, by, reason)],
                    expected=snapshot.catalog_version,
                )
                return
            except ConcurrencyConflict:
                continue

    @staticmethod
    def _view(record: ApprovalRecord) -> dict[str, Any]:
        return {
            "approval_id": record.approval_id,
            "tool": record.tool,
            "version": record.version,
            "hash": record.hash,
            "state": record.state.value,
            "approved_by": [{"role": r, "by": w} for r, w in record.approvals],
            "waiting_for": (
                []
                if not record.pending
                else list(record.roles[len(record.approvals) :])
            ),
        }


__all__ = [
    "ApprovalService",
    "DEFAULT_TTL_MS",
    "InMemoryToolApprovalStore",
    "LedgerApprover",
    "approval_proof",
    "approvers_of",
    "is_approved",
    "proof_valid",
]
