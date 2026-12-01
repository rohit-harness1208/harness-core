"""Shared logic of the log-backed stores: stamping, idempotency, optimistic
catalog locking, validation by folding, and the hash chain.

The rules that every store must obey live in functions here (``plan_append``,
``conflict_error``, ``check_scope``, ``author_of``), so the database store runs
exactly the same logic inside its transaction and the contract tests hold all
stores to one behaviour.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from abc import abstractmethod
from typing import Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import (
    ConcurrencyConflict,
    IntegrityError,
)
from control_plane.agent.adaptive.domain.events import (
    GENESIS,
    Actor,
    Envelope,
    Event,
    IntegrityAnchor,
    ToolVersionEvent,
    body_from_dict,
    seal,
    verify_chain,
)
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.domain.projection import apply, fold, fold_onto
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


def check_scope(scope: Scope, envelopes: Sequence[Envelope]) -> None:
    """Refuse a log holding an event stamped for another tenant or user (the
    hash chain alone would accept a whole log moved to the wrong scope)."""
    for env in envelopes:
        if env.tenant != scope.tenant_id or env.principal != scope.user_id:
            raise IntegrityError(
                f"event {env.seq} of this log belongs to another scope",
                hint="the stored log was moved or edited; it is refused",
            )


def conflict_error(
    expected: int, actual: int, changed: Sequence[str]
) -> ConcurrencyConflict:
    """The conflict the model can act on: what it expected, what is true now and
    which tools changed in between."""
    names = ", ".join(sorted(set(changed))) or "the catalog"
    return ConcurrencyConflict(
        f"the tool catalog changed since you looked at it (changed: {names})",
        hint="read it again (tool op='list' or 'read') and retry on what you see",
        details={"expected": expected, "actual": actual},
    )


def changed_tools(envelopes: Sequence[Envelope], since_version: int) -> list[str]:
    """Names of the tools touched by catalog events after the first
    ``since_version`` of them."""
    names: list[str] = []
    seen = 0
    for env in envelopes:
        if env.type != ToolVersionEvent.TYPE:
            continue
        seen += 1
        if seen > since_version:
            names.append(json.loads(env.body_json)["tool"])
    return names


def author_of(envelopes: Sequence[Envelope], tool: str, version_hash: str) -> str:
    """Who wrote the version with ``version_hash`` (its draft event's ``by``)."""
    for env in envelopes:
        if env.type != ToolVersionEvent.TYPE:
            continue
        body = json.loads(env.body_json)
        if (
            body["tool"] == tool
            and body["hash"] == version_hash
            and body.get("content") is not None
        ):
            return str(body.get("by", ""))
    return ""


def anchor_event(stored: Sequence[Envelope], by: str, reason: str = "") -> Event:
    """The ``integrity_anchor`` event vouching for the legacy log ``stored``."""
    return Event(
        f"anchor-{len(stored)}-{stored[-1].hash[:16]}",
        IntegrityAnchor(
            anchored_seq=len(stored),
            anchored_hash=stored[-1].hash,
            reason=reason or "keys introduced",
            by=by,
        ),
    )


@dataclasses.dataclass(frozen=True)
class Appended:
    """What an append would do: the whole result list (stored and fresh, in
    request order) and the fresh envelopes to persist (none when idempotent)."""

    result: list[Envelope]
    fresh: list[Envelope]


def plan_append(
    scope: Scope,
    stored_by_id: Mapping[str, Envelope],
    last_seq: int,
    last_hash: str,
    events: Sequence[Event],
    *,
    ts_ms: int,
    actor: Actor,
    keys: Optional[KeyRing] = None,
) -> Appended:
    """Stamp and chain the events not stored yet; a stored id is returned as it
    is (idempotent), consumes no sequence number and does not move the chain."""
    by_id = dict(stored_by_id)
    seq, prev = last_seq, last_hash
    fresh: list[Envelope] = []
    result: list[Envelope] = []
    for event in events:
        known = by_id.get(event.id)
        if known is not None:
            result.append(known)
            continue
        seq += 1
        envelope = seal(
            seq=seq,
            event=event,
            ts_ms=ts_ms,
            tenant=scope.tenant_id,
            principal=scope.user_id,
            actor=actor,
            prev_hash=prev,
            keys=keys,
        )
        prev = envelope.hash
        by_id[envelope.id] = envelope
        fresh.append(envelope)
        result.append(envelope)
    return Appended(result, fresh)


def fold_fresh(
    scope: Scope,
    records: Mapping[str, ToolRecord],
    version: int,
    fresh: Sequence[Envelope],
) -> tuple[dict[str, ToolRecord], int, set[str]]:
    """Fold ``fresh`` onto a copy of ``records``: illegal moves raise before
    anything is stored. Returns the records, the catalog version and the names
    whose record changed."""
    updated = dict(records)
    touched: set[str] = set()
    for env in fresh:
        if env.type != ToolVersionEvent.TYPE:
            continue
        body = env.body
        assert isinstance(body, ToolVersionEvent)
        apply(updated, scope, body)
        touched.add(body.tool)
        version += 1
    return updated, version, touched


class LogBackedStore(ToolStore):
    """A ``ToolStore`` over any ``_read``/``_persist`` pair of one scope's log."""

    def __init__(
        self,
        clock: Clock,
        keys: Optional[KeyRing] = None,
        *,
        incremental: bool = False,
    ) -> None:
        self.clock = clock
        self.keys = keys
        self._lock = asyncio.Lock()
        #: False (default): every load verifies the whole chain and folds the
        #: whole log. True: keep the verified prefix and its fold per scope and
        #: only verify and fold what was appended since (same results; a
        #: prefix edited behind the store's back is then not re-detected until
        #: the process restarts). Measured in registry-scale (DESIGN R2).
        self.incremental = incremental
        self._trusted: dict[str, tuple[int, str, dict, int]] = {}
        self._index: dict[str, tuple[int, dict]] = {}
        # Highest (seq, hash) this process has verified per log: a store that
        # later shows less was rolled back (truncated), which no chain can show.
        self._seen: dict[str, tuple[int, str]] = {}

    @abstractmethod
    def _read(self, scope: Scope) -> list[Envelope]:
        """Every stored envelope of ``scope``, in order (unverified)."""

    @abstractmethod
    def _persist(self, scope: Scope, envelopes: list[Envelope]) -> None:
        """Durably append ``envelopes`` (they follow the stored ones)."""

    def _verified(self, scope: Scope) -> list[Envelope]:
        return self._checked(scope)[0]

    def _checked(self, scope: Scope) -> tuple[list[Envelope], int]:
        """``(envelopes, verified prefix length)``: with ``incremental`` the
        prefix is the trusted one still matching the log's head, else 0."""
        envelopes = self._read(scope)
        start = 0
        if self.incremental:
            cached = self._trusted.get(scope.key)
            if (
                cached is not None
                and len(envelopes) >= cached[0]
                and (cached[0] == 0 or envelopes[cached[0] - 1].hash == cached[1])
            ):
                start = cached[0]
        verify_chain(envelopes, self.keys, start=start)
        check_scope(scope, envelopes)
        self._check_not_rolled_back(scope, envelopes)
        return envelopes, start

    def _folded(self, scope: Scope) -> tuple[list[Envelope], dict, int]:
        envelopes, start = self._checked(scope)
        if self.incremental and start:
            _, _, records, version = self._trusted[scope.key]
            records, version = fold_onto(
                dict(records), version, scope, envelopes[start:]
            )
        else:
            records, version = fold_onto({}, 0, scope, envelopes)
        if self.incremental and envelopes:
            self._trusted[scope.key] = (
                len(envelopes),
                envelopes[-1].hash,
                records,
                version,
            )
        return envelopes, records, version

    def _ids(self, scope: Scope, stored: list[Envelope]) -> dict[str, Envelope]:
        """Envelopes by id, for idempotent appends (rebuilt only when the log
        grew, when ``incremental``)."""
        if not self.incremental:
            return {e.id: e for e in stored}
        known = self._index.get(scope.key)
        if known is None or known[0] != len(stored):
            known = (len(stored), {e.id: e for e in stored})
            self._index[scope.key] = known
        return known[1]

    def _check_not_rolled_back(
        self, scope: Scope, envelopes: Sequence[Envelope]
    ) -> None:
        seen = self._seen.get(scope.key)
        if seen is not None:
            seq, last = seen
            if len(envelopes) < seq or (seq and envelopes[seq - 1].hash != last):
                raise IntegrityError(
                    "the stored log is shorter than, or differs from, what this "
                    "process already verified",
                    hint="events were deleted or replaced; the log is refused",
                )
        if envelopes:
            self._seen[scope.key] = (len(envelopes), envelopes[-1].hash)

    async def reanchor(self, scope: Scope, *, by: str, reason: str = "") -> bool:
        """Vouch for a log written before keys existed: append a keyed
        ``integrity_anchor`` event naming its last event. Returns False when
        the log is empty or already sealed. The operator who calls this is
        trusting the log as it stands (the one trust-on-first-use step)."""
        if self.keys is None:
            raise IntegrityError("re-anchoring needs a key ring")
        async with self._lock:
            stored = self._read(scope)
            verify_chain(stored, self.keys, allow_legacy_tail=True)
            check_scope(scope, stored)
            if not stored or stored[-1].key_id:
                return False
            planned = plan_append(
                scope,
                {e.id: e for e in stored},
                len(stored),
                stored[-1].hash,
                [anchor_event(stored, by, reason)],
                ts_ms=self.clock.now_ms(),
                actor=Actor("operator:" + by),
                keys=self.keys,
            )
            self._persist(scope, planned.fresh)
            return True

    async def load(self, scope: Scope) -> Snapshot:
        _, records, version = self._folded(scope)
        return Snapshot(dict(records) if self.incremental else records, version)

    async def read_log(self, scope: Scope, after_seq: int = 0) -> list[Envelope]:
        return [e for e in self._verified(scope) if e.seq > after_seq]

    def _append_locked(
        self,
        scope: Scope,
        events: Sequence[Event],
        actor: Actor,
        expected_catalog_version: Optional[int],
    ) -> list[Envelope]:
        stored, records, version = self._folded(scope)
        by_id = self._ids(scope, stored)
        if events and all(event.id in by_id for event in events):
            # A retry of an append that already landed: no conflict, no change.
            return [by_id[event.id] for event in events]
        if expected_catalog_version is not None and expected_catalog_version != version:
            raise conflict_error(
                expected_catalog_version,
                version,
                changed_tools(stored, expected_catalog_version),
            )
        planned = plan_append(
            scope,
            by_id,
            len(stored),
            stored[-1].hash if stored else GENESIS,
            events,
            ts_ms=self.clock.now_ms(),
            actor=actor,
            keys=self.keys,
        )
        if planned.fresh:
            fold_fresh(scope, records, version, planned.fresh)  # raises if illegal
            self._persist(scope, planned.fresh)
        return planned.result

    async def append(
        self,
        scope: Scope,
        events: Sequence[Event],
        *,
        actor: Actor,
        expected_catalog_version: Optional[int] = None,
    ) -> list[Envelope]:
        async with self._lock:
            return self._append_locked(scope, events, actor, expected_catalog_version)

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
        tenant = scope.tenant_scope()
        async with self._lock:
            user_log = self._verified(scope)
            tenant_log = self._verified(tenant)
            tenant_ids = {e.id: e for e in tenant_log}
            promo = tenant_ids.get(tenant_event_id(promotion_id, "promo"))
            if promo is not None and tenant_event_id(promotion_id, "active") in (
                tenant_ids
            ):
                # Applied before (maybe only half, after a crash): finish it.
                body = json.loads(promo.body_json)
                if body.get("tool") != tool or body.get("hash") != version_hash:
                    raise ConcurrencyConflict(
                        "this promotion id was used for a different tool version",
                        hint="use a fresh promotion id",
                    )
                if user_event_id(promotion_id) not in {e.id for e in user_log}:
                    self._append_raw(
                        scope, [(user_event_id(promotion_id), promo)], actor
                    )
                return PromotionResult(
                    tool, version_hash, int(body["tenant_version"]), replayed=True
                )
            user_records, _ = fold(scope, user_log)
            tenant_records, tenant_version = fold(tenant, tenant_log)
            plan = plan_promotion(
                scope,
                tool,
                version_hash,
                decision,
                promotion_id,
                user_record=user_records.get(tool),
                tenant_record=tenant_records.get(tool),
                author=author_of(user_log, tool, version_hash),
            )
            self._append_locked(tenant, plan.tenant_events, actor, tenant_version)
            self._append_locked(scope, plan.user_events, actor, None)
            return PromotionResult(tool, version_hash, plan.tenant_version)

    def _append_raw(
        self, scope: Scope, items: Sequence[tuple[str, Envelope]], actor: Actor
    ) -> None:
        """Append the bodies of stored envelopes to ``scope`` under new ids."""
        events = [
            Event(new_id, body_from_dict(env.type, json.loads(env.body_json)))
            for new_id, env in items
        ]
        self._append_locked(scope, events, actor, None)

    async def import_log(self, scope: Scope, envelopes: Sequence[Envelope]) -> int:
        """Copy a verified log in as it is (hashes cover time, tenant and user,
        so nothing is re-stamped). The scope's stored log must be empty or a
        prefix of ``envelopes``; anything else is refused. Returns how many
        events were added."""
        verify_chain(list(envelopes), self.keys, allow_legacy_tail=True)
        check_scope(scope, envelopes)
        fold(scope, envelopes)  # the imported log must fold
        async with self._lock:
            stored = self._verified(scope)
            if len(stored) > len(envelopes) or any(
                a != b for a, b in zip(stored, envelopes)
            ):
                raise IntegrityError(
                    "the target already holds a different log for this scope",
                    hint="migrate into an empty store, or into one this log extends",
                )
            extra = list(envelopes[len(stored) :])
            if extra:
                self._persist(scope, extra)
            return len(extra)


__all__ = [
    "Appended",
    "LogBackedStore",
    "anchor_event",
    "author_of",
    "changed_tools",
    "check_scope",
    "conflict_error",
    "fold_fresh",
    "plan_append",
]
