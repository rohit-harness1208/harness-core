"""Rows of the durable trust state: approval and write-call streams and the
folded rows beside them. Given the caller's ``Session``; nothing here commits.

The repository knows rows; the rules (hash chain, single use, final outcomes)
are in ``domain/durable.py`` and the stores. Writers lock the folded row
(``FOR UPDATE``; SQLite serialises writers per database) and the unique and
partial unique indexes are the last line of defence across processes.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError as DbIntegrityError
from sqlalchemy.orm import Session

from control_plane.agent.adaptive.domain.durable import StreamEntry
from control_plane.database.models.agent import (
    AdaptiveApproval,
    AdaptiveApprovalEvent,
    AdaptiveWriteCall,
    AdaptiveWriteEvent,
)

UNSETTLED_VALUES = ("accepted", "may_have_applied")


class WriteRace(Exception):
    """A unique key was taken by another writer first."""


@dataclasses.dataclass(frozen=True)
class ApprovalRow:
    approval_id: str
    tenant_id: str
    state: str
    record_json: str
    last_seq: int
    last_hash: str
    expires_at_ms: int


@dataclasses.dataclass(frozen=True)
class WriteRow:
    call_id: str
    request_hash: str
    outcome: str
    basis: str
    evidence: str
    pending_json: Optional[str]
    updated_ms: int
    last_seq: int
    last_hash: str


def _entry(row) -> StreamEntry:
    return StreamEntry(
        row.seq, row.ts_ms, row.kind, row.body_json, row.prev_hash, row.hash
    )


def _approval_row(r: AdaptiveApproval) -> ApprovalRow:
    return ApprovalRow(
        r.approval_id,
        r.tenant_id,
        r.state,
        r.record_json,
        r.last_seq,
        r.last_hash,
        r.expires_at_ms,
    )


def _write_row(r: AdaptiveWriteCall) -> WriteRow:
    return WriteRow(
        r.call_id,
        r.request_hash,
        r.outcome,
        r.basis,
        r.evidence,
        r.pending_json,
        r.updated_ms,
        r.last_seq,
        r.last_hash,
    )


class ApprovalRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def lock(self, approval_id: str) -> Optional[ApprovalRow]:
        row = self.session.execute(
            select(AdaptiveApproval)
            .where(AdaptiveApproval.approval_id == approval_id)
            .with_for_update()
        ).scalar_one_or_none()
        return _approval_row(row) if row else None

    def get(self, approval_id: str) -> Optional[ApprovalRow]:
        row = self.session.execute(
            select(AdaptiveApproval).where(AdaptiveApproval.approval_id == approval_id)
        ).scalar_one_or_none()
        return _approval_row(row) if row else None

    def entries(self, approval_id: str) -> list[StreamEntry]:
        rows = self.session.execute(
            select(AdaptiveApprovalEvent)
            .where(AdaptiveApprovalEvent.approval_id == approval_id)
            .order_by(AdaptiveApprovalEvent.seq)
        ).scalars()
        return [_entry(r) for r in rows]

    def append(
        self,
        entry: StreamEntry,
        approval_id: str,
        *,
        tenant: str,
        author: str,
        tool: str,
        version_hash: str,
        state: str,
        record_json: str,
        expires_at_ms: int,
        created_ms: int,
        create: bool,
    ) -> None:
        """Store ``entry`` and move the folded row; ``WriteRace`` when another
        writer took the sequence number, the id or the live-request slot."""
        try:
            with self.session.begin_nested():
                self.session.add(
                    AdaptiveApprovalEvent(
                        approval_id=approval_id,
                        seq=entry.seq,
                        ts_ms=entry.ts_ms,
                        kind=entry.kind,
                        body_json=entry.body_json,
                        prev_hash=entry.prev_hash,
                        hash=entry.hash,
                    )
                )
                if create:
                    self.session.add(
                        AdaptiveApproval(
                            approval_id=approval_id,
                            tenant_id=tenant,
                            author=author,
                            tool=tool,
                            version_hash=version_hash,
                            state=state,
                            record_json=record_json,
                            expires_at_ms=expires_at_ms,
                            created_ms=created_ms,
                            last_seq=entry.seq,
                            last_hash=entry.hash,
                        )
                    )
                else:
                    result = self.session.execute(
                        update(AdaptiveApproval)
                        .where(
                            AdaptiveApproval.approval_id == approval_id,
                            AdaptiveApproval.last_seq == entry.seq - 1,
                        )
                        .values(
                            state=state,
                            record_json=record_json,
                            last_seq=entry.seq,
                            last_hash=entry.hash,
                        )
                    )
                    if result.rowcount != 1:
                        raise WriteRace(approval_id)
                self.session.flush()
        except DbIntegrityError as exc:
            raise WriteRace(approval_id) from exc

    def refold(
        self, approval_id: str, *, state: str, record_json: str, seq: int, hash: str
    ) -> None:
        """Repair the folded row from the stream."""
        self.session.execute(
            update(AdaptiveApproval)
            .where(AdaptiveApproval.approval_id == approval_id)
            .values(state=state, record_json=record_json, last_seq=seq, last_hash=hash)
        )

    def for_version(self, tenant: str, tool: str, version_hash: str) -> list[str]:
        return list(
            self.session.execute(
                select(AdaptiveApproval.approval_id).where(
                    AdaptiveApproval.tenant_id == tenant,
                    AdaptiveApproval.tool == tool,
                    AdaptiveApproval.version_hash == version_hash,
                )
            ).scalars()
        )

    def pending_ids(self, tenant: str) -> list[str]:
        return list(
            self.session.execute(
                select(AdaptiveApproval.approval_id)
                .where(
                    AdaptiveApproval.tenant_id == tenant,
                    AdaptiveApproval.state == "pending",
                )
                .order_by(AdaptiveApproval.created_ms, AdaptiveApproval.approval_id)
            ).scalars()
        )

    def ids_in_state(self, state: str) -> list[str]:
        return list(
            self.session.execute(
                select(AdaptiveApproval.approval_id).where(
                    AdaptiveApproval.state == state
                )
            ).scalars()
        )

    def all_ids(self) -> list[str]:
        return list(
            self.session.execute(select(AdaptiveApprovalEvent.approval_id).distinct())
            .scalars()
            .all()
        )

    def max_ts(self) -> int:
        return int(
            self.session.execute(
                select(func.coalesce(func.max(AdaptiveApprovalEvent.ts_ms), 0))
            ).scalar_one()
        )


class WriteCallRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def lock(self, call_id: str) -> Optional[WriteRow]:
        row = self.session.execute(
            select(AdaptiveWriteCall)
            .where(AdaptiveWriteCall.call_id == call_id)
            .with_for_update()
        ).scalar_one_or_none()
        return _write_row(row) if row else None

    def get(self, call_id: str) -> Optional[WriteRow]:
        row = self.session.execute(
            select(AdaptiveWriteCall).where(AdaptiveWriteCall.call_id == call_id)
        ).scalar_one_or_none()
        return _write_row(row) if row else None

    def entries(self, call_id: str) -> list[StreamEntry]:
        rows = self.session.execute(
            select(AdaptiveWriteEvent)
            .where(AdaptiveWriteEvent.call_id == call_id)
            .order_by(AdaptiveWriteEvent.seq)
        ).scalars()
        return [_entry(r) for r in rows]

    def blocker(self, request_hash: str) -> Optional[str]:
        return self.session.execute(
            select(AdaptiveWriteCall.call_id)
            .where(
                AdaptiveWriteCall.request_hash == request_hash,
                AdaptiveWriteCall.outcome.in_(UNSETTLED_VALUES),
            )
            .limit(1)
        ).scalar_one_or_none()

    def append(
        self,
        entry: StreamEntry,
        call_id: str,
        *,
        request_hash: str,
        outcome: str,
        basis: str,
        evidence: str,
        pending_json: Optional[str],
        updated_ms: int,
        create: bool,
        fold: bool = True,
    ) -> None:
        try:
            with self.session.begin_nested():
                self.session.add(
                    AdaptiveWriteEvent(
                        call_id=call_id,
                        seq=entry.seq,
                        ts_ms=entry.ts_ms,
                        kind=entry.kind,
                        body_json=entry.body_json,
                        prev_hash=entry.prev_hash,
                        hash=entry.hash,
                    )
                )
                if create:
                    self.session.add(
                        AdaptiveWriteCall(
                            call_id=call_id,
                            request_hash=request_hash,
                            outcome=outcome,
                            basis=basis,
                            evidence=evidence,
                            pending_json=pending_json,
                            updated_ms=updated_ms,
                            last_seq=entry.seq,
                            last_hash=entry.hash,
                        )
                    )
                else:
                    values = dict(last_seq=entry.seq, last_hash=entry.hash)
                    if fold:
                        values.update(
                            outcome=outcome,
                            basis=basis,
                            evidence=evidence,
                            updated_ms=updated_ms,
                        )
                    result = self.session.execute(
                        update(AdaptiveWriteCall)
                        .where(
                            AdaptiveWriteCall.call_id == call_id,
                            AdaptiveWriteCall.last_seq == entry.seq - 1,
                        )
                        .values(**values)
                    )
                    if result.rowcount != 1:
                        raise WriteRace(call_id)
                self.session.flush()
        except DbIntegrityError as exc:
            raise WriteRace(call_id) from exc

    def refold(self, call_id: str, **values) -> None:
        self.session.execute(
            update(AdaptiveWriteCall)
            .where(AdaptiveWriteCall.call_id == call_id)
            .values(**values)
        )

    def unsettled(self, older_than_ms: Optional[int] = None) -> list[WriteRow]:
        query = select(AdaptiveWriteCall).where(
            AdaptiveWriteCall.outcome.in_(UNSETTLED_VALUES)
        )
        if older_than_ms is not None:
            query = query.where(AdaptiveWriteCall.updated_ms <= older_than_ms)
        rows = self.session.execute(
            query.order_by(AdaptiveWriteCall.updated_ms)
        ).scalars()
        return [_write_row(r) for r in rows]

    def all_ids(self) -> list[str]:
        return list(
            self.session.execute(select(AdaptiveWriteEvent.call_id).distinct())
            .scalars()
            .all()
        )

    def max_ts(self) -> int:
        return int(
            self.session.execute(
                select(func.coalesce(func.max(AdaptiveWriteEvent.ts_ms), 0))
            ).scalar_one()
        )
