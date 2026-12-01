"""Rows of the durable on-behalf-of state: stream entries and the folded head of
each stream. Given the caller's ``Session``; nothing here commits. The rules
(hash chain, keyed MAC, compare-and-swap) live in ``trust/obo/streams.py``."""

from __future__ import annotations

import dataclasses
from typing import Optional

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError as DbIntegrityError
from sqlalchemy.orm import Session

from control_plane.database.models.agent import AdaptiveOboEvent, AdaptiveOboStream


class OboRace(Exception):
    """Another writer took the sequence number (or the key) first."""


@dataclasses.dataclass(frozen=True)
class EntryRow:
    seq: int
    ts_ms: int
    kind: str
    body_json: str
    prev_hash: str
    hash: str
    key_id: str
    mac: str


@dataclasses.dataclass(frozen=True)
class HeadRow:
    stream_kind: str
    stream_key: str
    tenant_id: str
    user_id: str
    connector: str
    state: str
    last_seq: int
    last_hash: str


def _head(r: AdaptiveOboStream) -> HeadRow:
    return HeadRow(
        r.stream_kind,
        r.stream_key,
        r.tenant_id,
        r.user_id,
        r.connector,
        r.state,
        r.last_seq,
        r.last_hash,
    )


class OboStreamRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def lock(self, kind: str, key: str) -> Optional[HeadRow]:
        row = self.session.execute(
            select(AdaptiveOboStream)
            .where(
                AdaptiveOboStream.stream_kind == kind,
                AdaptiveOboStream.stream_key == key,
            )
            .with_for_update()
        ).scalar_one_or_none()
        return _head(row) if row else None

    def head(self, kind: str, key: str) -> Optional[HeadRow]:
        row = self.session.execute(
            select(AdaptiveOboStream).where(
                AdaptiveOboStream.stream_kind == kind,
                AdaptiveOboStream.stream_key == key,
            )
        ).scalar_one_or_none()
        return _head(row) if row else None

    def entries(self, kind: str, key: str) -> list[EntryRow]:
        rows = self.session.execute(
            select(AdaptiveOboEvent)
            .where(
                AdaptiveOboEvent.stream_kind == kind,
                AdaptiveOboEvent.stream_key == key,
            )
            .order_by(AdaptiveOboEvent.seq)
        ).scalars()
        return [
            EntryRow(
                r.seq,
                r.ts_ms,
                r.kind,
                r.body_json,
                r.prev_hash,
                r.hash,
                r.key_id,
                r.mac,
            )
            for r in rows
        ]

    def append(
        self,
        kind: str,
        key: str,
        entry: EntryRow,
        *,
        tenant: str,
        user: str,
        connector: str,
        state: str,
        create: bool,
    ) -> None:
        """Store ``entry`` and move the head; ``OboRace`` when another writer
        took the sequence number or the stream key first."""
        try:
            with self.session.begin_nested():
                self.session.add(
                    AdaptiveOboEvent(
                        stream_kind=kind,
                        stream_key=key,
                        seq=entry.seq,
                        ts_ms=entry.ts_ms,
                        kind=entry.kind,
                        body_json=entry.body_json,
                        prev_hash=entry.prev_hash,
                        hash=entry.hash,
                        key_id=entry.key_id,
                        mac=entry.mac,
                    )
                )
                if create:
                    self.session.add(
                        AdaptiveOboStream(
                            stream_kind=kind,
                            stream_key=key,
                            tenant_id=tenant,
                            user_id=user,
                            connector=connector,
                            state=state,
                            last_seq=entry.seq,
                            last_hash=entry.hash,
                            updated_ms=entry.ts_ms,
                        )
                    )
                else:
                    result = self.session.execute(
                        update(AdaptiveOboStream)
                        .where(
                            AdaptiveOboStream.stream_kind == kind,
                            AdaptiveOboStream.stream_key == key,
                            AdaptiveOboStream.last_seq == entry.seq - 1,
                        )
                        .values(
                            state=state,
                            last_seq=entry.seq,
                            last_hash=entry.hash,
                            updated_ms=entry.ts_ms,
                        )
                    )
                    if result.rowcount != 1:
                        raise OboRace(f"{kind}:{key}")
                self.session.flush()
        except DbIntegrityError as exc:
            raise OboRace(f"{kind}:{key}") from exc

    def refold(
        self, kind: str, key: str, *, state: str, seq: int, hash: str, ts_ms: int
    ) -> None:
        self.session.execute(
            update(AdaptiveOboStream)
            .where(
                AdaptiveOboStream.stream_kind == kind,
                AdaptiveOboStream.stream_key == key,
            )
            .values(state=state, last_seq=seq, last_hash=hash, updated_ms=ts_ms)
        )

    def keys(
        self,
        kind: str,
        *,
        tenant: Optional[str] = None,
        user: Optional[str] = None,
        connector: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[str]:
        q = select(AdaptiveOboStream.stream_key).where(
            AdaptiveOboStream.stream_kind == kind
        )
        if tenant is not None:
            q = q.where(AdaptiveOboStream.tenant_id == tenant)
        if user is not None:
            q = q.where(AdaptiveOboStream.user_id == user)
        if connector is not None:
            q = q.where(AdaptiveOboStream.connector == connector)
        if state is not None:
            q = q.where(AdaptiveOboStream.state == state)
        return list(
            self.session.execute(q.order_by(AdaptiveOboStream.stream_key)).scalars()
        )

    def all_keys(self) -> list[tuple[str, str]]:
        return [
            (a, b)
            for a, b in self.session.execute(
                select(
                    AdaptiveOboEvent.stream_kind, AdaptiveOboEvent.stream_key
                ).distinct()
            ).all()
        ]

    def max_ts(self) -> int:
        return int(
            self.session.execute(
                select(func.coalesce(func.max(AdaptiveOboEvent.ts_ms), 0))
            ).scalar_one()
        )
