"""Adapter from ``OboBroker`` to the ``OboExchanger`` port the ``HostBroker``
calls. This is what replaces the dev ``MockOboExchanger``.

For each credential marked ``obo`` the host broker passes the caller, the
acting agent and the exact request; this adapter finds the rep's grant,
authorises the call (capability, proof of possession, grant limits, audit
intent) and returns the upstream token and the headers to inject (including the
DPoP proof). A refusal is an ``OboError`` whose ``code`` the host broker returns
as the call's error: nothing is sent and there is no fallback identity.
"""

from __future__ import annotations

from typing import Any, Mapping

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.trust.obo.broker import (
    Authorization,
    OboBroker,
)
from control_plane.agent.adaptive.trust.obo.dpop import origin_of
from control_plane.agent.adaptive.trust.obo.types import (
    OboCall,
    OboError,
    OboPrincipal,
)
from control_plane.agent.adaptive.trust.ports import (
    DelegatedToken,
    OboExchanger,
    Principal,
)


class OboBrokerExchanger(OboExchanger):
    def __init__(self, broker: OboBroker) -> None:
        self.broker = broker
        self._open: dict[str, Authorization] = {}

    async def exchange(
        self,
        principal: Principal,
        actor: Actor,
        *,
        audience: str,
        scopes: tuple[str, ...],
    ) -> DelegatedToken:
        raise OboError(
            "obo_unavailable", "a delegated token is only issued for a request"
        )

    async def exchange_for_call(
        self,
        principal: Principal,
        actor: Actor,
        *,
        audience: str,
        method: str,
        url: str,
        body: Any = None,
    ) -> DelegatedToken:
        worker = actor.worker_chain[-1] if actor.worker_chain else ""
        auth = await self.broker.authorize_for(
            OboPrincipal(principal.tenant, principal.user),
            audience,
            OboCall(method, url, body),
            worker=worker,
        )
        self._open[auth.call_id] = auth
        return DelegatedToken(
            value=auth.token,
            expires_at_ms=0,
            token_type=auth.token_type,
            headers=auth.headers,
            call_ref=auth.call_id,
        )

    async def finish(self, call_ref: str, outcome: str, detail: str = "") -> None:
        auth = self._open.pop(call_ref, None)
        if auth is not None:
            await self.broker.record_result(auth, outcome, detail)

    async def report(
        self,
        principal: Principal,
        *,
        audience: str,
        url: str,
        status: int,
        headers: Mapping[str, str],
        final: bool,
    ) -> bool:
        """True: the request was not processed, retry it once (a resource asked
        for a DPoP nonce, or a cached token went stale and a fresh one can be
        minted). A second 401 puts the grant in ``needs_reconsent``."""
        if status != 401:
            return False
        who = OboPrincipal(principal.tenant, principal.user)
        grant = self.broker.grants.root_for(who, audience)
        if grant is None:
            return False
        lowered = {k.lower(): v for k, v in headers.items()}
        challenge = lowered.get("www-authenticate", "")
        if not final and "use_dpop_nonce" in challenge and lowered.get("dpop-nonce"):
            self.broker.remember_resource_nonce(
                audience, origin_of(url) + "/", lowered["dpop-nonce"]
            )
            return True
        if not final and self.broker.invalidate_upstream(grant.id):
            return True
        if final:
            self.broker.report_upstream_auth_failure(grant.id)
        return False


__all__ = ["OboBrokerExchanger"]
