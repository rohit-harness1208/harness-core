"""Database-backed ``ToolApprovalStore`` and ``OutcomeLedger``.

Both are event sourced like the tool store: an append-only, hash-chained stream
per approval id / call id is the truth and a folded row per key (locked by
writers, indexed for queries) is derived and repaired from it.

Why separate streams and not a fold of the tool store's log: that log is per
scope (tenant and user) and is the audit and activation record, while these
need (a) lookup by id alone across scopes, (b) an atomic compare-and-swap per
approval so two admins racing on one approval have exactly one winner, (c) a
record the instant before a write leaves the host (a synchronous, cross-process
"one unsettled write per request hash" claim) and (d) state the log never held
(cancel, expiry, the in-flight marker, the read-back context). The tool log
keeps recording approvals and outcomes for audit and for ``LedgerApprover``.

Expiry across restarts: ``DurableExpiryClock`` gives expiry a time base that
survives a restart. It starts at ``max(wall clock, newest stored entry)`` (a
wall clock stepped back can not revive an approval that stored history proves
older) and then advances only with the monotonic clock.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import AbstractContextManager
from typing import Any, Callable, Optional

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalRecord,
    ApprovalState,
)
from control_plane.agent.adaptive.domain.durable import (
    CONFLICT,
    FINAL,
    GENESIS,
    OUTCOME,
    UNSETTLED,
    fold_approval,
    fold_write,
    next_approval_step,
    record_to_dict,
    seal_entry,
    verify_stream,
)
from control_plane.agent.adaptive.domain.errors import (
    ApprovalConflict,
    IntegrityError,
    WriteBlocked,
)
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.writes import (
    PendingWrite,
    UnsettledWrite,
    WriteOutcome,
)
from control_plane.agent.adaptive.ports import Clock
from control_plane.agent.adaptive.trust.ports import OutcomeLedger, ToolApprovalStore
from control_plane.agent.repositories.adaptive_trust import (
    ApprovalRepository,
    WriteCallRepository,
    WriteRace,
)

TransactionFactory = Callable[[], AbstractContextManager[Any]]


def _transaction(factory: Optional[TransactionFactory]):
    if factory is not None:
        return factory()
    from control_plane.database.engine import transaction

    return transaction()


def _parsed(entries) -> list[tuple[str, dict[str, Any]]]:
    return [(e.kind, json.loads(e.body_json)) for e in entries]


class DurableExpiryClock(Clock):
    """A ``Clock`` whose ``monotonic_ms`` and ``now_ms`` both read the durable
    time base (see the module docstring), so the timestamps the stores write are
    never behind what the history already shows, even after a wall clock step.
    Based at construction time; the first read also looks up the newest stored timestamp."""

    def __init__(self, inner: Clock, high_water: Callable[[], int]) -> None:
        self.inner = inner
        self._high_water = high_water
        # time passes from construction (process start), not from first use;
        # only the database read for the high-water mark is lazy
        self._wall0 = inner.now_ms()
        self._mono0 = inner.monotonic_ms()
        self._base: Optional[int] = None

    def now_ms(self) -> int:
        return self.monotonic_ms()

    def monotonic_ms(self) -> int:
        if self._base is None:
            self._base = max(self._wall0, self._high_water())
        return self._base + (self.inner.monotonic_ms() - self._mono0)


# ------------------------------------------------------------------ approvals


class DbToolApprovalStore(ToolApprovalStore):
    def __init__(
        self, clock: Clock, *, transaction: Optional[TransactionFactory] = None
    ) -> None:
        self.clock = clock
        self._transaction = transaction

    def _tx(self):
        return _transaction(self._transaction)

    # ---- loading (the stream is the truth; the folded row is repaired)

    def _load(
        self, repo: ApprovalRepository, approval_id: str
    ) -> Optional[ApprovalRecord]:
        entries = repo.entries(approval_id)
        if not entries:
            return None
        verify_stream(approval_id, entries)
        record = fold_approval(approval_id, _parsed(entries))
        row = repo.get(approval_id)
        if row is not None and (
            row.last_seq != entries[-1].seq
            or row.last_hash != entries[-1].hash
            or row.state != record.state.value
        ):
            repo.refold(
                approval_id,
                state=record.state.value,
                record_json=canonical_json(record_to_dict(record)),
                seq=entries[-1].seq,
                hash=entries[-1].hash,
            )
        return record

    # ---- port

    async def put(self, record: ApprovalRecord, by: str = "") -> None:
        await asyncio.to_thread(self._put_sync, record, by)

    def _put_sync(self, record: ApprovalRecord, by: str) -> None:
        now = self.clock.now_ms()  # before the transaction: the clock may read the db
        with self._tx() as session:
            repo = ApprovalRepository(session)
            row = repo.lock(record.approval_id)
            entries = repo.entries(record.approval_id)  # the stream decides
            stored = None
            if entries:
                verify_stream(record.approval_id, entries)
                stored = fold_approval(record.approval_id, _parsed(entries))
            if stored is not None and stored.tenant != record.tenant:
                raise ApprovalConflict(f"approval {record.approval_id} is not yours")
            kind, body = next_approval_step(stored, record, by)
            prev = entries[-1].hash if entries else GENESIS
            entry = seal_entry(
                record.approval_id,
                len(entries) + 1,
                now,
                kind,
                body,
                prev,
            )
            new = fold_approval(
                record.approval_id,
                [*_parsed(entries), (kind, json.loads(entry.body_json))],
            )
            try:
                repo.append(
                    entry,
                    record.approval_id,
                    tenant=new.tenant,
                    author=new.author,
                    tool=new.tool,
                    version_hash=new.hash,
                    state=new.state.value,
                    record_json=canonical_json(record_to_dict(new)),
                    expires_at_ms=new.expires_at_ms,
                    created_ms=new.created_ms,
                    create=row is None,
                )
            except WriteRace as race:
                raise ApprovalConflict(
                    f"approval {record.approval_id} was changed by someone else",
                    hint="read it again; another approver may have acted",
                ) from race

    async def get(self, approval_id: str) -> Optional[ApprovalRecord]:
        return await asyncio.to_thread(self._get_sync, approval_id)

    def _get_sync(self, approval_id: str) -> Optional[ApprovalRecord]:
        with self._tx() as session:
            return self._load(ApprovalRepository(session), approval_id)

    async def for_version(
        self, tenant: str, tool: str, version_hash: str
    ) -> list[ApprovalRecord]:
        def run() -> list[ApprovalRecord]:
            with self._tx() as session:
                repo = ApprovalRepository(session)
                found = (
                    self._load(repo, i)
                    for i in repo.for_version(tenant, tool, version_hash)
                )
                return [r for r in found if r is not None]

        return await asyncio.to_thread(run)

    async def pending(self, tenant: str) -> list[ApprovalRecord]:
        def run() -> list[ApprovalRecord]:
            with self._tx() as session:
                repo = ApprovalRepository(session)
                found = (self._load(repo, i) for i in repo.pending_ids(tenant))
                return [r for r in found if r is not None and r.pending]

        return await asyncio.to_thread(run)

    # ---- for the startup job

    def pending_all(self) -> list[ApprovalRecord]:
        with self._tx() as session:
            repo = ApprovalRepository(session)
            found = (self._load(repo, i) for i in repo.ids_in_state("pending"))
            return [r for r in found if r is not None and r.pending]

    def approved_all(self) -> list[ApprovalRecord]:
        with self._tx() as session:
            repo = ApprovalRepository(session)
            found = (self._load(repo, i) for i in repo.ids_in_state("approved"))
            return [r for r in found if r is not None]

    def verify_all(self) -> int:
        """Verify every stream and repair every folded row; returns how many
        streams were checked. A broken stream raises ``IntegrityError``."""
        with self._tx() as session:
            repo = ApprovalRepository(session)
            ids = repo.all_ids()
            for approval_id in ids:
                self._load(repo, approval_id)
            return len(ids)

    def high_water_ms(self) -> int:
        with self._tx() as session:
            return ApprovalRepository(session).max_ts()


# --------------------------------------------------------------------- writes


class DbOutcomeLedger(OutcomeLedger):
    """Sync, like the port (a write is rare and the ledger must answer before
    the request leaves). Safe across processes: the stream/folded-row lock
    serialises one call, and a partial unique index allows at most one
    unsettled write per request hash."""

    def __init__(
        self, clock: Clock, *, transaction: Optional[TransactionFactory] = None
    ) -> None:
        self.clock = clock
        self._transaction = transaction

    def _tx(self):
        return _transaction(self._transaction)

    @staticmethod
    def _body(rh, outcome, basis, evidence, pending) -> dict[str, Any]:
        body: dict[str, Any] = {
            "request_hash": rh,
            "outcome": outcome.value,
            "basis": basis,
            "evidence": evidence[:2000],
        }
        if pending is not None:
            body["pending"] = pending.to_dict()
        return body

    def _state(self, repo: WriteCallRepository, call_id: str):
        entries = repo.entries(call_id)
        if not entries:
            return [], None
        verify_stream(call_id, entries)
        return entries, fold_write(call_id, _parsed(entries))

    def record(
        self,
        call_id: str,
        request_hash: str,
        outcome: WriteOutcome,
        basis: str,
        evidence: str = "",
        pending: Optional[PendingWrite] = None,
    ) -> None:
        now = self.clock.now_ms()  # before the transaction: the clock may read the db
        with self._tx() as session:
            repo = WriteCallRepository(session)
            self._record(
                repo, now, call_id, request_hash, outcome, basis, evidence, pending
            )

    def _record(
        self, repo, now, call_id, request_hash, outcome, basis, evidence, pending
    ) -> None:
        row = repo.lock(call_id)
        entries, state = self._state(repo, call_id)
        if state is not None and state.request_hash != request_hash:
            raise IntegrityError(f"call {call_id!r} was recorded for another request")
        body = self._body(request_hash, outcome, basis, evidence, pending)
        prev = entries[-1].hash if entries else GENESIS
        pending_json = canonical_json(pending.to_dict()) if pending else None
        if state is not None and state.outcome in FINAL:
            if state.outcome is outcome:
                return  # idempotent repeat
            # a late contradicting settlement: history only, the first final wins
            repo.append(
                seal_entry(call_id, len(entries) + 1, now, CONFLICT, body, prev),
                call_id,
                request_hash=request_hash,
                outcome=state.outcome.value,
                basis=state.basis,
                evidence=state.evidence,
                pending_json=None,
                updated_ms=now,
                create=False,
                fold=False,
            )
            return
        entry = seal_entry(call_id, len(entries) + 1, now, OUTCOME, body, prev)
        try:
            repo.append(
                entry,
                call_id,
                request_hash=request_hash,
                outcome=outcome.value,
                basis=basis,
                evidence=evidence[:2000],
                pending_json=pending_json,
                updated_ms=now,
                create=row is None,
            )
        except WriteRace as race:
            blocker = repo.blocker(request_hash) or call_id
            raise WriteBlocked(blocker) from race

    def claim(
        self, call_id: str, request_hash: str, pending: Optional[PendingWrite] = None
    ) -> Optional[str]:
        now = self.clock.now_ms()
        with self._tx() as session:
            repo = WriteCallRepository(session)
            if repo.get(call_id) is not None:
                return call_id
            blocker = repo.blocker(request_hash)
            if blocker is not None:
                return blocker
            try:
                self._record(
                    repo,
                    now,
                    call_id,
                    request_hash,
                    WriteOutcome.MAY_HAVE_APPLIED,
                    "in_flight",
                    "",
                    pending,
                )
            except WriteBlocked as blocked:
                return blocked.blocker
            return None

    def blocking(self, request_hash: str) -> Optional[str]:
        with self._tx() as session:
            return WriteCallRepository(session).blocker(request_hash)

    def outcome(self, call_id: str) -> Optional[WriteOutcome]:
        with self._tx() as session:
            row = WriteCallRepository(session).get(call_id)
            return WriteOutcome(row.outcome) if row else None

    def settle(self, call_id: str, verdict, basis: str) -> None:
        now = self.clock.now_ms()
        with self._tx() as session:
            repo = WriteCallRepository(session)
            row = repo.get(call_id)
            if row is None:
                raise KeyError(call_id)
            self._record(
                repo,
                now,
                call_id,
                row.request_hash,
                verdict.outcome,
                basis,
                verdict.evidence,
                None,
            )

    def unsettled(self, older_than_ms: Optional[int] = None) -> list[UnsettledWrite]:
        with self._tx() as session:
            repo = WriteCallRepository(session)
            return [
                UnsettledWrite(
                    r.call_id,
                    r.request_hash,
                    WriteOutcome(r.outcome),
                    r.basis,
                    r.updated_ms,
                    PendingWrite.from_dict(json.loads(r.pending_json))
                    if r.pending_json
                    else None,
                )
                for r in repo.unsettled(older_than_ms)
            ]

    def history(self, call_id: str) -> list[tuple[str, dict[str, Any]]]:
        with self._tx() as session:
            entries = WriteCallRepository(session).entries(call_id)
            verify_stream(call_id, entries)
            return _parsed(entries)

    def verify_all(self) -> int:
        """Verify every stream and repair every folded row."""
        with self._tx() as session:
            repo = WriteCallRepository(session)
            ids = repo.all_ids()
            for call_id in ids:
                entries, state = self._state(repo, call_id)
                row = repo.get(call_id)
                if state is not None and (
                    row is None
                    or row.outcome != state.outcome.value
                    or row.last_seq != entries[-1].seq
                    or row.last_hash != entries[-1].hash
                ):
                    repo.refold(
                        call_id,
                        outcome=state.outcome.value,
                        basis=state.basis,
                        evidence=state.evidence,
                        last_seq=entries[-1].seq,
                        last_hash=entries[-1].hash,
                    )
            return len(ids)

    def high_water_ms(self) -> int:
        with self._tx() as session:
            return WriteCallRepository(session).max_ts()


__all__ = [
    "DbOutcomeLedger",
    "DbToolApprovalStore",
    "DurableExpiryClock",
    "FINAL",
    "UNSETTLED",
    "ApprovalState",
]
