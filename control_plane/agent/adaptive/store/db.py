"""Database-backed ``ToolStore``: the event log in three tables.

- ``adaptive_tool_events``: the append-only, hash-chained log of each scope
  (tenant and user; the tenant-wide scope has its own log). Source of truth.
- ``adaptive_tool_heads``: one row per log (last seq and hash, catalog version,
  which seq the cache was folded to). Writers lock it (``FOR UPDATE``) and move
  it with a compare-and-swap, so racing writers are serialised per scope and the
  loser of an optimistic race gets a ``ConcurrencyConflict`` naming what changed.
- ``adaptive_tool_records``: the materialized fold (one row per tool), written
  in the same transaction as the events it reflects.

Sequence numbers come from the head, inside the transaction, never from an
auto-increment: a rolled-back or idempotent append cannot leave a hole (the
harness-next D-1 defect). An id that is already stored returns the stored event.

Reads (``load``) take the fast path when the cache agrees with the head: the
last event's hash is the head's, and the digest of the cache rows matches. Any
disagreement (a cache row or head edited, or simply stale) rebuilds from the
log with the full chain verified; a broken log raises ``IntegrityError``. The
cache is derived data, so corrupting it self-heals while corrupting the log
fails closed. ``verify="full"`` verifies the whole chain on every load and
append (stricter, linear in the log); ``verify_scope`` does it on demand.

Transactions come from ``control_plane.database.engine.transaction`` (one per
call, in a worker thread: the port is async, the repositories take a sync
``Session``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from contextlib import AbstractContextManager
from typing import Any, Callable, Literal, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import (
    ConcurrencyConflict,
    IntegrityError,
)
from control_plane.agent.adaptive.domain.events import (
    GENESIS,
    Actor,
    Envelope,
    Event,
    ToolVersionEvent,
    body_from_dict,
    verify_chain,
    verify_link,
)
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.domain.projection import (
    fold,
    record_from_json,
    record_to_json,
    records_digest,
)
from control_plane.agent.adaptive.domain.promotion import (
    PromotionDecision,
    PromotionResult,
    plan_promotion,
    tenant_event_id,
    user_event_id,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolRecord
from control_plane.agent.adaptive.ports import Clock, Snapshot, ToolStore
from control_plane.agent.adaptive.store.base import (
    anchor_event,
    author_of,
    changed_tools,
    check_scope,
    conflict_error,
    fold_fresh,
    plan_append,
)
from control_plane.agent.repositories.adaptive_tools import (
    AdaptiveToolRepository,
    HeadRow,
    WriteRace,
)

TENANT_USER_KEY = "*"
EMPTY_DIGEST = records_digest({})

#: One unit of work: ``with factory() as session`` commits on success.
TransactionFactory = Callable[[], AbstractContextManager[Any]]


def _key(scope: Scope) -> tuple[str, str]:
    return scope.tenant_id, scope.user_id or TENANT_USER_KEY


@dataclasses.dataclass
class _State:
    records: dict[str, ToolRecord]
    texts: dict[str, str]
    version: int
    seq: int
    rebuilt: bool


class DbToolStore(ToolStore):
    def __init__(
        self,
        clock: Clock,
        *,
        transaction: Optional[TransactionFactory] = None,
        verify: Literal["tail", "full"] = "tail",
        keys: Optional[KeyRing] = None,
    ) -> None:
        if verify not in ("tail", "full"):
            raise ValueError("verify must be 'tail' or 'full'")
        self.clock = clock
        self.verify = verify
        self._transaction = transaction
        self.keys = keys
        # What this process itself verified per log: (seq, last hash, cache
        # digest). With keys the cached fold is trusted only if it equals this
        # (the digest column is unkeyed, so a writer could edit it with the
        # rows); anything else is rebuilt from the MAC-verified log. A log
        # that later shows less than was verified was rolled back.
        self._verified_heads: dict[tuple[str, str], tuple[int, str, str]] = {}

    def _tx(self) -> AbstractContextManager[Any]:
        if self._transaction is not None:
            return self._transaction()
        from control_plane.database.engine import transaction

        return transaction()

    # ------------------------------------------------------------- state

    def _rebuild(
        self, repo: AdaptiveToolRepository, scope: Scope, head: HeadRow
    ) -> _State:
        """Fold the log up to ``head`` with the whole chain verified."""
        tenant, user = _key(scope)
        stored = repo.events(tenant, user)
        if len(stored) < head.last_seq:
            raise IntegrityError(
                "the event log is shorter than its head says",
                hint="stored events were deleted; the log is refused",
            )
        envelopes = stored[: head.last_seq]
        verify_chain(envelopes, self.keys)
        check_scope(scope, envelopes)
        self._check_rollback(scope, envelopes)
        last = envelopes[-1].hash if envelopes else GENESIS
        if last != head.last_hash:
            raise IntegrityError(
                "the event log does not end where its head says",
                hint="the head or the log was edited; the log is refused",
            )
        records, version = fold(scope, envelopes)
        if version != head.catalog_version:
            raise IntegrityError(
                "the catalog version of the head disagrees with the log",
                hint="the head was edited; the log is refused",
            )
        texts = {name: record_to_json(rec) for name, rec in records.items()}
        self._remember(scope, head.last_seq, last, records_digest(texts))
        return _State(dict(records), texts, version, head.last_seq, True)

    def _check_rollback(self, scope: Scope, envelopes: Sequence[Envelope]) -> None:
        seen = self._verified_heads.get(_key(scope))
        if seen is not None and (
            len(envelopes) < seen[0]
            or (seen[0] and envelopes[seen[0] - 1].hash != seen[1])
        ):
            raise IntegrityError(
                "the stored log is shorter than, or differs from, what this "
                "process already verified",
                hint="events were deleted or replaced; the log is refused",
            )

    def _remember(self, scope: Scope, seq: int, last: str, digest: str) -> None:
        self._verified_heads[_key(scope)] = (seq, last, digest)

    def _from_cache(
        self, repo: AdaptiveToolRepository, scope: Scope, head: HeadRow
    ) -> Optional[_State]:
        """The cached fold when it provably matches the head; None otherwise."""
        tenant, user = _key(scope)
        if self.keys is not None and self._verified_heads.get(_key(scope)) != (
            head.last_seq,
            head.last_hash,
            head.cache_digest,
        ):
            return None  # not verified by this process: rebuild from the log
        tail = repo.event_at(tenant, user, head.last_seq)
        if tail is None or tail.hash != head.last_hash:
            return None
        if tail.tenant != scope.tenant_id or tail.principal != scope.user_id:
            return None
        try:
            verify_link(tail, self.keys)
        except IntegrityError:
            return None
        texts = repo.cache_rows(tenant, user)
        if records_digest(texts) != head.cache_digest:
            return None
        try:
            records = {name: record_from_json(scope, t) for name, t in texts.items()}
        except IntegrityError:
            return None
        if any(name != rec.name for name, rec in records.items()):
            return None
        return _State(records, texts, head.catalog_version, head.last_seq, False)

    def _state(
        self, repo: AdaptiveToolRepository, scope: Scope, head: HeadRow
    ) -> _State:
        if head.last_seq == 0:
            tenant, user = _key(scope)
            if repo.events(tenant, user):
                raise IntegrityError(
                    "events exist for a log whose head is empty",
                    hint="the head was edited; the log is refused",
                )
            return _State({}, {}, 0, 0, False)
        if self.verify == "tail" and head.cache_seq == head.last_seq:
            cached = self._from_cache(repo, scope, head)
            if cached is not None:
                return cached
        return self._rebuild(repo, scope, head)

    def _locked_head(self, repo: AdaptiveToolRepository, scope: Scope) -> HeadRow:
        """The scope's head, row-locked; created for a log that has none yet."""
        tenant, user = _key(scope)
        head = repo.head(tenant, user, lock=True)
        if head is None:
            repo.create_head(tenant, user, GENESIS, EMPTY_DIGEST)
            head = repo.head(tenant, user, lock=True)
        if head is None:  # pragma: no cover - the row we just created
            raise ConcurrencyConflict("could not open the log", hint="retry")
        return head

    # ------------------------------------------------------------- reads

    def _load_sync(self, scope: Scope) -> Snapshot:
        tenant, user = _key(scope)
        with self._tx() as session:
            repo = AdaptiveToolRepository(session)
            head = repo.head(tenant, user)
            if head is None:
                if repo.count_events(tenant, user):
                    raise IntegrityError(
                        "events exist for a log with no head",
                        hint="the head was deleted; the log is refused",
                    )
                return Snapshot({}, 0)
            state = self._state(repo, scope, head)
        if state.rebuilt and self.verify == "tail":
            self._refresh_cache(scope, state)
        return Snapshot(state.records, state.version)

    def _refresh_cache(self, scope: Scope, state: _State) -> None:
        """Store a rebuilt fold, if the log has not moved on meanwhile."""
        tenant, user = _key(scope)
        try:
            with self._tx() as session:
                repo = AdaptiveToolRepository(session)
                head = repo.head(tenant, user, lock=True)
                if head is None or head.last_seq != state.seq:
                    return
                repo.write_cache(tenant, user, state.texts, keep=state.texts)
                repo.advance_head(
                    tenant,
                    user,
                    expected_seq=head.last_seq,
                    head=dataclasses.replace(
                        head,
                        cache_seq=head.last_seq,
                        cache_digest=records_digest(state.texts),
                    ),
                )
        except Exception:  # a failed cache refresh must never fail a read
            return

    def _read_log_sync(self, scope: Scope, after_seq: int) -> list[Envelope]:
        tenant, user = _key(scope)
        with self._tx() as session:
            repo = AdaptiveToolRepository(session)
            head = repo.head(tenant, user)  # head first: the log is never behind it
            stored = repo.events(tenant, user)
        verify_chain(stored, self.keys)
        check_scope(scope, stored)
        self._check_rollback(scope, stored)
        if head is None:
            if stored:
                raise IntegrityError(
                    "events exist for a log with no head",
                    hint="the head was deleted; the log is refused",
                )
            return []
        if len(stored) < head.last_seq or (
            head.last_seq and stored[head.last_seq - 1].hash != head.last_hash
        ):
            raise IntegrityError(
                "the event log does not match its head",
                hint="stored events were deleted or edited; the log is refused",
            )
        return [e for e in stored if e.seq > after_seq]

    async def load(self, scope: Scope) -> Snapshot:
        return await asyncio.to_thread(self._load_sync, scope)

    async def read_log(self, scope: Scope, after_seq: int = 0) -> list[Envelope]:
        return await asyncio.to_thread(self._read_log_sync, scope, after_seq)

    async def verify_scope(self, scope: Scope) -> int:
        """Verify the whole log against its head; returns its length."""
        return len(await self.read_log(scope))

    def _scopes_sync(self, tenant: Optional[str]) -> list[Scope]:
        with self._tx() as session:
            keys = AdaptiveToolRepository(session).scopes(tenant)
        return [Scope(t, None if u == TENANT_USER_KEY else u) for t, u in keys]

    async def scopes(self, tenant: Optional[str] = None) -> list[Scope]:
        return await asyncio.to_thread(self._scopes_sync, tenant)

    # ------------------------------------------------------------ writes

    def _append_in_tx(
        self,
        repo: AdaptiveToolRepository,
        scope: Scope,
        events: Sequence[Event],
        actor: Actor,
        expected: Optional[int],
    ) -> list[Envelope]:
        tenant, user = _key(scope)
        head = self._locked_head(repo, scope)
        known = repo.events_with_ids(tenant, user, [e.id for e in events])
        if events and all(e.id in known for e in events):
            return [known[e.id] for e in events]  # a retry that already landed
        state = self._state(repo, scope, head)
        if expected is not None and expected != state.version:
            tools = repo.events(tenant, user, types=[ToolVersionEvent.TYPE])
            raise conflict_error(
                expected, state.version, changed_tools(tools, expected)
            )
        planned = plan_append(
            scope,
            known,
            head.last_seq,
            head.last_hash,
            events,
            ts_ms=self.clock.now_ms(),
            actor=actor,
            keys=self.keys,
        )
        if not planned.fresh:
            return planned.result
        records, version, touched = fold_fresh(
            scope, state.records, state.version, planned.fresh
        )
        repo.add_events(tenant, user, planned.fresh)
        upserts = {name: record_to_json(records[name]) for name in touched}
        texts = {**state.texts, **upserts}
        if state.rebuilt:
            repo.write_cache(tenant, user, texts, keep=texts)
        else:
            repo.write_cache(tenant, user, upserts)
        last = planned.fresh[-1]
        moved = repo.advance_head(
            tenant,
            user,
            expected_seq=head.last_seq,
            head=HeadRow(last.seq, last.hash, version, last.seq, records_digest(texts)),
        )
        if not moved:
            raise ConcurrencyConflict(
                "another writer changed this scope at the same moment",
                hint="read the catalog again (tool op='list') and retry",
            )
        return planned.result

    def _append_sync(
        self,
        scope: Scope,
        events: Sequence[Event],
        actor: Actor,
        expected: Optional[int],
    ) -> list[Envelope]:
        try:
            with self._tx() as session:
                return self._append_in_tx(
                    AdaptiveToolRepository(session), scope, events, actor, expected
                )
        except WriteRace as error:
            raise ConcurrencyConflict(
                "another writer stored an event at the same moment",
                hint="read the catalog again (tool op='list') and retry",
            ) from error

    async def append(
        self,
        scope: Scope,
        events: Sequence[Event],
        *,
        actor: Actor,
        expected_catalog_version: Optional[int] = None,
    ) -> list[Envelope]:
        return await asyncio.to_thread(
            self._append_sync, scope, list(events), actor, expected_catalog_version
        )

    # ---------------------------------------------------------- promotion

    def _promote_sync(
        self,
        scope: Scope,
        tool: str,
        version_hash: str,
        decision: PromotionDecision,
        promotion_id: str,
        actor: Actor,
    ) -> PromotionResult:
        tenant_scope = scope.tenant_scope()
        try:
            with self._tx() as session:
                repo = AdaptiveToolRepository(session)
                # Lock both heads in one global order: no deadlock between promotions.
                for each in sorted((scope, tenant_scope), key=_key):
                    self._locked_head(repo, each)
                t, tu = _key(tenant_scope)
                u, uu = _key(scope)
                promo_id = tenant_event_id(promotion_id, "promo")
                active_id = tenant_event_id(promotion_id, "active")
                seen = repo.events_with_ids(t, tu, [promo_id, active_id])
                if len(seen) == 2:  # applied before (maybe only half): finish it
                    body = json.loads(seen[promo_id].body_json)
                    if body.get("tool") != tool or body.get("hash") != version_hash:
                        raise ConcurrencyConflict(
                            "this promotion id was used for a different tool version",
                            hint="use a fresh promotion id",
                        )
                    self._append_in_tx(
                        repo,
                        scope,
                        [
                            Event(
                                user_event_id(promotion_id),
                                body_from_dict("tool_promotion", body),
                            )
                        ],
                        actor,
                        None,
                    )
                    return PromotionResult(
                        tool, version_hash, int(body["tenant_version"]), replayed=True
                    )
                user_head = repo.head(u, uu)
                tenant_head = repo.head(t, tu)
                assert user_head is not None and tenant_head is not None
                user_state = self._state(repo, scope, user_head)
                tenant_state = self._state(repo, tenant_scope, tenant_head)
                tool_events = repo.events(u, uu, types=[ToolVersionEvent.TYPE])
                plan = plan_promotion(
                    scope,
                    tool,
                    version_hash,
                    decision,
                    promotion_id,
                    user_record=user_state.records.get(tool),
                    tenant_record=tenant_state.records.get(tool),
                    author=author_of(tool_events, tool, version_hash),
                )
                self._append_in_tx(
                    repo, tenant_scope, plan.tenant_events, actor, tenant_state.version
                )
                self._append_in_tx(repo, scope, plan.user_events, actor, None)
                return PromotionResult(tool, version_hash, plan.tenant_version)
        except WriteRace as error:
            raise ConcurrencyConflict(
                "another writer stored an event at the same moment",
                hint="retry the promotion",
            ) from error

    async def promote(
        self,
        scope: Scope,
        tool: str,
        version_hash: str,
        decision: PromotionDecision,
        *,
        promotion_id: str,
        actor: Actor,
    ) -> PromotionResult:
        return await asyncio.to_thread(
            self._promote_sync,
            scope,
            tool,
            version_hash,
            decision,
            promotion_id,
            actor,
        )

    # ------------------------------------------------------------- import

    def _import_sync(self, scope: Scope, envelopes: Sequence[Envelope]) -> int:
        verify_chain(list(envelopes), self.keys, allow_legacy_tail=True)
        check_scope(scope, envelopes)
        records, version = fold(scope, envelopes)
        tenant, user = _key(scope)
        try:
            with self._tx() as session:
                repo = AdaptiveToolRepository(session)
                head = self._locked_head(repo, scope)
                stored = repo.events(tenant, user)[: head.last_seq]
                if stored:  # the stored part must verify (a legacy tail may wait)
                    verify_chain(stored, self.keys, allow_legacy_tail=True)
                    check_scope(scope, stored)
                if len(stored) > len(envelopes) or any(
                    a != b for a, b in zip(stored, envelopes)
                ):
                    raise IntegrityError(
                        "the target already holds a different log for this scope",
                        hint="migrate into an empty store, or into one this log extends",
                    )
                extra = list(envelopes[len(stored) :])
                if not extra:
                    return 0
                repo.add_events(tenant, user, extra)
                texts = {n: record_to_json(r) for n, r in records.items()}
                repo.write_cache(tenant, user, texts, keep=texts)
                last = extra[-1]
                if not repo.advance_head(
                    tenant,
                    user,
                    expected_seq=head.last_seq,
                    head=HeadRow(
                        last.seq, last.hash, version, last.seq, records_digest(texts)
                    ),
                ):
                    raise ConcurrencyConflict(
                        "the target changed during the import", hint="run it again"
                    )
                return len(extra)
        except WriteRace as error:
            raise ConcurrencyConflict(
                "the target changed during the import", hint="run it again"
            ) from error

    async def import_log(self, scope: Scope, envelopes: Sequence[Envelope]) -> int:
        """Copy a verified log in as it is (see ``LogBackedStore.import_log``)."""
        return await asyncio.to_thread(self._import_sync, scope, list(envelopes))

    # --------------------------------------------------------- re-anchoring

    def _reanchor_sync(self, scope: Scope, by: str, reason: str) -> bool:
        tenant, user = _key(scope)
        if self.keys is None:
            raise IntegrityError("re-anchoring needs a key ring")
        try:
            with self._tx() as session:
                repo = AdaptiveToolRepository(session)
                head = self._locked_head(repo, scope)
                stored = repo.events(tenant, user)[: head.last_seq]
                verify_chain(stored, self.keys, allow_legacy_tail=True)
                check_scope(scope, stored)
                if not stored or stored[-1].key_id:
                    return False
                records, version = fold(scope, stored)
                texts = {n: record_to_json(r) for n, r in records.items()}
                planned = plan_append(
                    scope,
                    {e.id: e for e in stored},
                    head.last_seq,
                    head.last_hash,
                    [anchor_event(stored, by, reason)],
                    ts_ms=self.clock.now_ms(),
                    actor=Actor("operator:" + by),
                    keys=self.keys,
                )
                repo.add_events(tenant, user, planned.fresh)
                repo.write_cache(tenant, user, texts, keep=texts)
                last = planned.fresh[-1]
                if not repo.advance_head(
                    tenant,
                    user,
                    expected_seq=head.last_seq,
                    head=HeadRow(
                        last.seq, last.hash, version, last.seq, records_digest(texts)
                    ),
                ):
                    raise ConcurrencyConflict(
                        "the log changed during re-anchoring", hint="run it again"
                    )
                return True
        except WriteRace as error:
            raise ConcurrencyConflict(
                "the log changed during re-anchoring", hint="run it again"
            ) from error

    async def reanchor(self, scope: Scope, *, by: str, reason: str = "") -> bool:
        """See ``LogBackedStore.reanchor``."""
        return await asyncio.to_thread(self._reanchor_sync, scope, by, reason)


__all__ = ["DbToolStore", "TransactionFactory"]
