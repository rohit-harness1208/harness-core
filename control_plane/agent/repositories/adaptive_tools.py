"""Rows of the adaptive tool store: events, heads and the fold cache.

Given the caller's ``Session``; nothing here commits (the caller's
``transaction()`` does). Every query filters on tenant and user key, so a
scope can never read or write another's rows. The repository knows rows, not
the domain's rules: sequencing, hashing and folding are the store's.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable, Optional, Sequence

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError as DbIntegrityError
from sqlalchemy.orm import Session

from control_plane.agent.adaptive.domain.events import Envelope
from control_plane.database.models.agent import (
    AdaptiveToolEvent,
    AdaptiveToolHead,
    AdaptiveToolRecord,
)


class WriteRace(Exception):
    """Another writer stored the same sequence number or event id first."""


@dataclasses.dataclass(frozen=True)
class HeadRow:
    last_seq: int
    last_hash: str
    catalog_version: int
    cache_seq: int
    cache_digest: str


def _envelope(row: AdaptiveToolEvent) -> Envelope:
    return Envelope(
        seq=row.seq,
        id=row.event_id,
        ts_ms=row.ts_ms,
        run_id=row.run_id,
        tenant=row.tenant_id,
        principal=row.principal,
        actor_json=row.actor_json,
        type=row.type,
        body_json=row.body_json,
        prev_hash=row.prev_hash,
        hash=row.hash,
        v=row.v,
        key_id=row.key_id or "",
        mac=row.mac or "",
    )


class AdaptiveToolRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # ---- heads ----

    def head(
        self, tenant: str, user_key: str, *, lock: bool = False
    ) -> Optional[HeadRow]:
        """The scope's head; ``lock`` takes a row lock (``FOR UPDATE``; a no-op
        on SQLite, which serialises writers per database)."""
        query = select(AdaptiveToolHead).where(
            AdaptiveToolHead.tenant_id == tenant, AdaptiveToolHead.user_key == user_key
        )
        if lock:
            query = query.with_for_update()
        row = self.session.execute(query).scalar_one_or_none()
        if row is None:
            return None
        return HeadRow(
            row.last_seq,
            row.last_hash,
            row.catalog_version,
            row.cache_seq,
            row.cache_digest,
        )

    def create_head(
        self, tenant: str, user_key: str, genesis: str, cache_digest: str
    ) -> bool:
        """Create the head of an empty log; False when another writer did first."""
        try:
            with self.session.begin_nested():
                self.session.add(
                    AdaptiveToolHead(
                        tenant_id=tenant,
                        user_key=user_key,
                        last_seq=0,
                        last_hash=genesis,
                        catalog_version=0,
                        cache_seq=0,
                        cache_digest=cache_digest,
                    )
                )
            return True
        except DbIntegrityError:
            return False

    def advance_head(
        self,
        tenant: str,
        user_key: str,
        *,
        expected_seq: int,
        head: HeadRow,
    ) -> bool:
        """Compare-and-swap: move the head to ``head`` only if it still stands
        at ``expected_seq``. False means another writer got there first."""
        result = self.session.execute(
            update(AdaptiveToolHead)
            .where(
                AdaptiveToolHead.tenant_id == tenant,
                AdaptiveToolHead.user_key == user_key,
                AdaptiveToolHead.last_seq == expected_seq,
            )
            .values(
                last_seq=head.last_seq,
                last_hash=head.last_hash,
                catalog_version=head.catalog_version,
                cache_seq=head.cache_seq,
                cache_digest=head.cache_digest,
            )
        )
        return result.rowcount == 1

    # ---- events ----

    def add_events(
        self, tenant: str, user_key: str, envelopes: Sequence[Envelope]
    ) -> None:
        for e in envelopes:
            self.session.add(
                AdaptiveToolEvent(
                    tenant_id=tenant,
                    user_key=user_key,
                    seq=e.seq,
                    event_id=e.id,
                    ts_ms=e.ts_ms,
                    run_id=e.run_id,
                    principal=e.principal,
                    actor_json=e.actor_json,
                    type=e.type,
                    body_json=e.body_json,
                    prev_hash=e.prev_hash,
                    hash=e.hash,
                    v=e.v,
                    key_id=e.key_id,
                    mac=e.mac,
                )
            )
        try:
            self.session.flush()
        except DbIntegrityError as error:
            raise WriteRace(str(error.orig)) from error

    def events(
        self,
        tenant: str,
        user_key: str,
        after_seq: int = 0,
        types: Optional[Iterable[str]] = None,
    ) -> list[Envelope]:
        query = select(AdaptiveToolEvent).where(
            AdaptiveToolEvent.tenant_id == tenant,
            AdaptiveToolEvent.user_key == user_key,
            AdaptiveToolEvent.seq > after_seq,
        )
        if types is not None:
            query = query.where(AdaptiveToolEvent.type.in_(list(types)))
        rows = self.session.execute(query.order_by(AdaptiveToolEvent.seq)).scalars()
        return [_envelope(r) for r in rows]

    def events_with_ids(
        self, tenant: str, user_key: str, ids: Sequence[str]
    ) -> dict[str, Envelope]:
        if not ids:
            return {}
        rows = self.session.execute(
            select(AdaptiveToolEvent).where(
                AdaptiveToolEvent.tenant_id == tenant,
                AdaptiveToolEvent.user_key == user_key,
                AdaptiveToolEvent.event_id.in_(list(ids)),
            )
        ).scalars()
        return {r.event_id: _envelope(r) for r in rows}

    def event_at(self, tenant: str, user_key: str, seq: int) -> Optional[Envelope]:
        row = self.session.execute(
            select(AdaptiveToolEvent).where(
                AdaptiveToolEvent.tenant_id == tenant,
                AdaptiveToolEvent.user_key == user_key,
                AdaptiveToolEvent.seq == seq,
            )
        ).scalar_one_or_none()
        return None if row is None else _envelope(row)

    def count_events(self, tenant: str, user_key: str) -> int:
        return self.session.execute(
            select(func.count())
            .select_from(AdaptiveToolEvent)
            .where(
                AdaptiveToolEvent.tenant_id == tenant,
                AdaptiveToolEvent.user_key == user_key,
            )
        ).scalar_one()

    def scopes(self, tenant: Optional[str] = None) -> list[tuple[str, str]]:
        """Every ``(tenant, user_key)`` that has a log (optionally one tenant's)."""
        query = select(AdaptiveToolHead.tenant_id, AdaptiveToolHead.user_key)
        if tenant is not None:
            query = query.where(AdaptiveToolHead.tenant_id == tenant)
        return sorted((t, u) for t, u in self.session.execute(query))

    # ---- the fold cache ----

    def cache_rows(self, tenant: str, user_key: str) -> dict[str, str]:
        rows = self.session.execute(
            select(AdaptiveToolRecord.name, AdaptiveToolRecord.record_json).where(
                AdaptiveToolRecord.tenant_id == tenant,
                AdaptiveToolRecord.user_key == user_key,
            )
        )
        return {name: text for name, text in rows}

    def write_cache(
        self,
        tenant: str,
        user_key: str,
        upserts: dict[str, str],
        *,
        keep: Optional[Iterable[str]] = None,
    ) -> None:
        """Store ``upserts`` (name -> record JSON). With ``keep``, rows of any
        other name are deleted (a full rebuild)."""
        scope = (
            AdaptiveToolRecord.tenant_id == tenant,
            AdaptiveToolRecord.user_key == user_key,
        )
        if keep is not None:
            self.session.execute(
                delete(AdaptiveToolRecord).where(
                    *scope, AdaptiveToolRecord.name.not_in(list(keep))
                )
            )
        if not upserts:
            return
        existing = {
            row.name: row
            for row in self.session.execute(
                select(AdaptiveToolRecord).where(
                    *scope, AdaptiveToolRecord.name.in_(list(upserts))
                )
            ).scalars()
        }
        for name, text in upserts.items():
            if name in existing:
                existing[name].record_json = text
            else:
                self.session.add(
                    AdaptiveToolRecord(
                        tenant_id=tenant,
                        user_key=user_key,
                        name=name,
                        record_json=text,
                    )
                )
        self.session.flush()


__all__ = ["AdaptiveToolRepository", "HeadRow", "WriteRace"]
