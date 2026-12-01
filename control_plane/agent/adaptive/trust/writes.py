"""Writes through the broker: outcomes, host-derived idempotency, read-back.

``WriteGuard.send`` is the only path a write takes. Rules (ported from
harness-next ``readback.ts`` / ``outcomes.ts`` and the owner's drills):

- the idempotency key is derived by the HOST from the version hash, the call id
  and the request hash, and forwarded upstream; a tool can not set it,
- an identical write is refused (``not_sent``, ``write_blocked``) while an
  earlier identical write is unsettled (``accepted`` or ``may_have_applied``),
- the same delivery twice (same call id and request) returns the first
  outcome and sends nothing,
- an uncertain write (connection lost after sending, timeout, 5xx) is NEVER
  retried: it is settled by a read-back, a read through the same broker (max 3
  reads) that must find the evidence the operation declared. No evidence stays
  ``may_have_applied`` unless the author declared ``absence_proves``,
- every outcome is a ``write_outcome`` event with its basis and evidence.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Any, Optional

from control_plane.agent.adaptive.domain.durable import FINAL, UNSETTLED
from control_plane.agent.adaptive.domain.events import Actor, WriteOutcomeEvent
from control_plane.agent.adaptive.domain.io import (
    IoOperation,
    Readback,
    path_problem,
    render,
)
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.writes import (
    PendingWrite,
    UnsettledWrite,
    Verdict,
    WriteOutcome,
    classify_status,
    idempotency_key,
    request_hash,
)
from control_plane.agent.adaptive.ports import (
    BrokerRequest,
    BrokerResponse,
    CallContext,
    CredentialBroker,
)
from control_plane.agent.adaptive.trust.ports import AuditSink, OutcomeLedger
from control_plane.connectors.sandbox.draft import IoResponse

MAX_READS = 3


class InMemoryOutcomeLedger(OutcomeLedger):
    """Process-local; same rules as the database ledger (a final outcome never
    changes, a late contradicting one is history only)."""

    def __init__(self) -> None:
        self._by_call: dict[str, tuple[str, WriteOutcome]] = {}
        self._pending: dict[str, PendingWrite] = {}
        self._basis: dict[str, str] = {}
        self._updated: dict[str, int] = {}
        self.history: list[tuple[str, WriteOutcome, str, str]] = []

    def record(
        self,
        call_id: str,
        request_hash: str,
        outcome: WriteOutcome,
        basis: str,
        evidence: str = "",
        pending: Optional[PendingWrite] = None,
    ) -> None:
        held = self._by_call.get(call_id)
        self.history.append((call_id, outcome, basis, evidence))
        if held is not None and held[1] in FINAL:
            return
        self._by_call[call_id] = (request_hash, outcome)
        self._basis[call_id] = basis
        self._updated[call_id] = len(self.history)
        if pending is not None:
            self._pending[call_id] = pending

    def blocking(self, request_hash: str) -> Optional[str]:
        for call_id, (rh, outcome) in self._by_call.items():
            if rh == request_hash and outcome in UNSETTLED:
                return call_id
        return None

    def outcome(self, call_id: str) -> Optional[WriteOutcome]:
        found = self._by_call.get(call_id)
        return found[1] if found else None

    def settle(self, call_id: str, verdict: Verdict, basis: str) -> None:
        rh, _ = self._by_call[call_id]
        self.record(call_id, rh, verdict.outcome, basis, verdict.evidence)

    def unsettled(self, older_than_ms: Optional[int] = None) -> list[UnsettledWrite]:
        return [
            UnsettledWrite(
                call_id,
                rh,
                outcome,
                self._basis.get(call_id, ""),
                self._updated.get(call_id, 0),
                self._pending.get(call_id),
            )
            for call_id, (rh, outcome) in self._by_call.items()
            if outcome in UNSETTLED
        ]


@dataclasses.dataclass
class _Delivered:
    response: IoResponse


class WriteGuard:
    def __init__(
        self,
        *,
        broker: CredentialBroker,
        ledger: OutcomeLedger,
        audit: AuditSink,
    ) -> None:
        self.broker = broker
        self.ledger = ledger
        self.audit = audit
        self._delivered: dict[str, _Delivered] = {}

    async def send(
        self,
        request: BrokerRequest,
        ctx: CallContext,
        operation: IoOperation,
        params: dict[str, str],
    ) -> IoResponse:
        rh = request_hash(
            request.connector,
            request.method.upper(),
            request.path,
            request.query,
            request.body,
        )
        delivery = f"{ctx.call_id}:{rh[:16]}"
        if delivery in self._delivered:  # re-delivery: the first outcome, no send
            return self._delivered[delivery].response
        recorded = self.ledger.outcome(delivery)
        if recorded is not None:  # re-delivery after a restart: never sent again
            return self._from_ledger(recorded)
        key = idempotency_key(ctx.version_hash, ctx.call_id, rh)
        keyed = dataclasses.replace(ctx, idempotency_key=key)
        # unsettled from the moment it may leave, claimed atomically (across
        # processes with a durable ledger): a crash or a parallel identical
        # write can not slip past
        blocker = self.ledger.claim(
            delivery, rh, self._pending_of(request, keyed, operation, params, key)
        )
        if blocker is not None:
            return await self._finish(
                ctx,
                delivery,
                rh,
                IoResponse(
                    0,
                    {
                        "error": "write_blocked",
                        "message": "an identical write is still unsettled; "
                        "it was not sent again",
                    },
                    WriteOutcome.NOT_SENT.value,
                ),
                WriteOutcome.NOT_SENT,
                "broker",
                f"blocked by {blocker}",
            )
        reply = await self.broker.call(request, keyed)
        outcome, basis, evidence = self._classify(reply)
        body: Any = reply.body
        status = reply.status
        if outcome is WriteOutcome.MAY_HAVE_APPLIED and operation.readback is not None:
            verdict = await self._read_back(
                request, keyed, operation.readback, params, key
            )
            if verdict.outcome is not WriteOutcome.MAY_HAVE_APPLIED:
                outcome, basis, evidence = verdict.outcome, "readback", verdict.evidence
                if outcome is WriteOutcome.APPLIED:
                    status = 200
                    body = {"verified_by": "readback", "evidence": evidence}
            else:
                evidence = verdict.evidence or evidence
        if outcome is WriteOutcome.MAY_HAVE_APPLIED:
            body = {
                "error": "uncertain",
                "message": "the write may have been applied; it will NOT be "
                "retried. Report this to the user as unconfirmed.",
            }
            status = 0
        response = IoResponse(status, body, outcome.value)
        return await self._finish(ctx, delivery, rh, response, outcome, basis, evidence)

    # ---------- parts ----------

    @staticmethod
    def _from_ledger(outcome: WriteOutcome) -> IoResponse:
        if outcome is WriteOutcome.APPLIED:
            return IoResponse(
                200,
                {"verified_by": "ledger", "evidence": "recorded earlier"},
                outcome.value,
            )
        return IoResponse(
            0,
            {
                "error": "already_delivered",
                "message": f"this call was already handled ({outcome.value}); "
                "it was not sent again",
            },
            outcome.value,
        )

    @staticmethod
    def _pending_of(
        request: BrokerRequest,
        ctx: CallContext,
        operation: IoOperation,
        params: dict[str, str],
        key: str,
    ) -> PendingWrite:
        readback = operation.readback
        fields: dict[str, str] = {}
        if readback is not None and isinstance(request.body, dict):
            text = " ".join(
                [readback.path, *readback.query.values(), *readback.contains]
            )
            for name in re.findall(r"\{body\.([^}]+)\}", text):
                value = request.body.get(name)
                if isinstance(value, (str, int, float)):
                    fields[name] = str(value)
        return PendingWrite(
            tenant=ctx.scope.tenant_id,
            user=ctx.scope.user_id or "",
            tool=ctx.tool,
            version_hash=ctx.version_hash,
            call_id=ctx.call_id,
            connector=request.connector,
            credential=request.credential,
            idempotency_key=key,
            run_id=ctx.run_id or "",
            principal=ctx.principal or "",
            params=dict(params),
            body_fields=fields,
            readback=readback.to_dict() if readback is not None else None,
        )

    async def reconcile(self, item: UnsettledWrite) -> Verdict:
        """Settle an unsettled write left by an earlier process: the declared
        read-back through the broker, never a re-send. Without a declared
        read-back it stays as it is (a person decides)."""
        p = item.pending
        if p is None or p.readback is None:
            return Verdict(item.outcome, "no declared read-back", 0)
        spec = p.readback
        readback = Readback(
            path=spec["path"],
            contains=tuple(spec.get("contains", ())),
            query=dict(spec.get("query", {})),
            absence_proves=bool(spec.get("absence_proves", False)),
        )
        scope = Scope(p.tenant, p.user or None)
        ctx = CallContext(
            scope=scope,
            run_id=p.run_id or None,
            principal=p.principal or None,
            actor=Actor("adaptive-reconcile", p.run_id or None),
            call_id=p.call_id,
            tool=p.tool,
            version_hash=p.version_hash,
        )
        request = BrokerRequest(
            connector=p.connector,
            method="POST",
            path="",
            body=dict(p.body_fields),
            credential=p.credential,
        )
        verdict = await self._read_back(
            request, ctx, readback, dict(p.params), p.idempotency_key
        )
        if verdict.outcome is not item.outcome:
            self.ledger.settle(item.call_id, verdict, "reconcile")
            await self.audit.record(
                scope,
                ctx.actor or Actor("adaptive-reconcile"),
                WriteOutcomeEvent(
                    call_id=p.call_id,
                    outcome=verdict.outcome.value,
                    basis="reconcile",
                    evidence=verdict.evidence[:400],
                ),
            )
        return verdict

    @staticmethod
    def _classify(reply: BrokerResponse) -> tuple[WriteOutcome, str, str]:
        if not reply.sent:
            return WriteOutcome.NOT_SENT, "broker", reply.error
        if reply.status == 0:  # sent, no reply: the response was lost
            return WriteOutcome.MAY_HAVE_APPLIED, "broker", reply.error or "no reply"
        return classify_status(reply.status), "broker", f"http {reply.status}"

    async def _read_back(
        self,
        request: BrokerRequest,
        ctx: CallContext,
        readback: Readback,
        params: dict[str, str],
        key: str,
    ) -> Verdict:
        values = {"idempotency_key": key}
        if isinstance(request.body, dict):
            for field, value in request.body.items():
                if isinstance(value, (str, int, float)):
                    values[f"body.{field}"] = str(value)
        values.update({f"path.{k}": v for k, v in params.items()})
        path = render(readback.path, values)
        query = {k: render(v, values) for k, v in readback.query.items()}
        needles = [render(c, values) for c in readback.contains]
        if path_problem(path) or path.count("/") != readback.path.count("/"):
            # a value from the write's body must not reshape the read's path
            return Verdict(WriteOutcome.MAY_HAVE_APPLIED, "unsafe read-back path", 0)
        last = ""
        for attempt in range(1, MAX_READS + 1):
            reply = await self.broker.call(
                BrokerRequest(
                    connector=request.connector,
                    method="GET",
                    path=path,
                    query=query,
                    credential=request.credential,
                    op="readback",
                ),
                dataclasses.replace(ctx, idempotency_key=None),
            )
            if reply.status == 200:
                text = canonical_json(reply.body) if reply.body is not None else ""
                digest = hashlib.sha256(text.encode()).hexdigest()[:16]
                if all(n in text for n in needles):
                    return Verdict(
                        WriteOutcome.APPLIED,
                        f"read GET {path} found {needles}; body sha256 {digest}",
                        attempt,
                    )
                if readback.absence_proves:
                    return Verdict(
                        WriteOutcome.NOT_APPLIED,
                        f"read GET {path} did not contain {needles}; the author "
                        f"declared absence conclusive; body sha256 {digest}",
                        attempt,
                    )
                last = f"read GET {path} did not contain the evidence"
                break
            if reply.status == 404 and readback.absence_proves:
                return Verdict(
                    WriteOutcome.NOT_APPLIED,
                    f"read GET {path} returned 404; the author declared absence conclusive",
                    attempt,
                )
            last = f"read GET {path} failed ({reply.status or reply.error})"
            if reply.error in ("rate_limited",):
                continue
            if reply.status in (0, 429, 502, 503, 504):
                continue
            break
        return Verdict(WriteOutcome.MAY_HAVE_APPLIED, last or "no read-back", MAX_READS)

    async def _finish(
        self,
        ctx: CallContext,
        delivery: str,
        rh: str,
        response: IoResponse,
        outcome: WriteOutcome,
        basis: str,
        evidence: str,
    ) -> IoResponse:
        self.ledger.record(delivery, rh, outcome, basis, evidence)
        actor = ctx.actor or Actor("adaptive", ctx.run_id)
        await self.audit.record(
            ctx.scope,
            actor,
            WriteOutcomeEvent(
                call_id=ctx.call_id,
                outcome=outcome.value,
                basis=basis,
                evidence=evidence[:400],
            ),
        )
        self._delivered[delivery] = _Delivered(response)
        return response


__all__ = ["InMemoryOutcomeLedger", "MAX_READS", "WriteGuard"]
