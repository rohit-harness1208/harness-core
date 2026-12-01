"""The host's side of ``io.request``: policy first, then fixtures or the broker.

Two mediators, one check. Both run ``check_request`` (domain/io.py) against the
declaration the version was approved with, so a request the declaration does
not allow never gets further:

- ``FixtureMediator`` (the gate's declared tests): answers from the version's
  own ``io.fixtures``; no broker, no network, no credential, no approval needed
  (nothing leaves the process).
- ``LiveMediator`` (a real call of an approved version): reads go to the broker;
  writes go through the ``WriteGuard`` (idempotency, ledger, read-back).
"""

from __future__ import annotations

from typing import Any, Mapping

from control_plane.agent.adaptive.domain.io import (
    IoDecl,
    IoRequestView,
    Refusal,
    check_request,
)
from control_plane.agent.adaptive.domain.writes import WriteOutcome
from control_plane.agent.adaptive.ports import (
    BrokerRequest,
    CallContext,
    CredentialBroker,
)
from control_plane.agent.adaptive.trust.writes import WriteGuard
from control_plane.connectors.sandbox.draft import IoRequest, IoResponse


def _view(request: IoRequest) -> IoRequestView:
    return IoRequestView(
        method=request.method,
        path=request.path,
        query=request.query,
        headers=request.headers,
        body=request.body,
        host=request.host,
    )


def _refused(refusal: Refusal, write: bool) -> IoResponse:
    return IoResponse(
        0,
        {"error": refusal.code, "message": refusal.message},
        WriteOutcome.NOT_SENT.value if write else "",
    )


class FixtureMediator:
    """Canned replies from the declaration (the tests of a version)."""

    def __init__(self, decl: IoDecl) -> None:
        self.decl = decl

    async def __call__(self, request: IoRequest, info: Mapping[str, Any]) -> IoResponse:
        checked = check_request(_view(request), self.decl)
        if isinstance(checked, Refusal):
            return _refused(checked, request.method.upper() not in ("GET", "HEAD"))
        operation, _ = checked
        for fixture in self.decl.fixtures:
            if fixture.method == operation.method and fixture.path == request.path:
                outcome = (
                    WriteOutcome.APPLIED.value
                    if operation.write and 200 <= fixture.status < 300
                    else ""
                )
                return IoResponse(fixture.status, fixture.body, outcome)
        return IoResponse(
            0,
            {
                "error": "no_fixture",
                "message": f"no fixture for {operation.method} {request.path}",
            },
        )


class LiveMediator:
    """Real requests of an approved version, through the broker."""

    def __init__(
        self,
        *,
        decl: IoDecl,
        broker: CredentialBroker,
        guard: WriteGuard,
        ctx: CallContext,
    ) -> None:
        self.decl = decl
        self.broker = broker
        self.guard = guard
        self.ctx = ctx

    async def __call__(self, request: IoRequest, info: Mapping[str, Any]) -> IoResponse:
        checked = check_request(_view(request), self.decl)
        if isinstance(checked, Refusal):
            return _refused(checked, request.method.upper() not in ("GET", "HEAD"))
        operation, params = checked
        host = request.host or self.decl.hosts[0]
        broker_request = BrokerRequest(
            connector=host,
            method=operation.method,
            path=request.path,
            body=request.body,
            query=dict(request.query),
            headers=dict(request.headers),
            credential=self.decl.credential,
            write=operation.write,
            op=operation.name,
        )
        if operation.write:
            return await self.guard.send(broker_request, self.ctx, operation, params)
        reply = await self.broker.call(broker_request, self.ctx)
        return IoResponse(reply.status, reply.body)


__all__ = ["FixtureMediator", "LiveMediator"]
