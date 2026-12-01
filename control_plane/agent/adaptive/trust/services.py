"""The trust layer wired together, and how a turn gets its pieces from it.

``TrustServices`` holds what lives once per process (approval service, broker,
write guard, draft sandbox, ledger). ``AdaptiveServices.toolbelt`` asks it for:

- the approver (``LedgerApprover``: approval by the ledger, never by itself),
- the desk the forge parks pending versions with,
- the gate's ``io_check`` (declared hosts and credential against the
  deployment's allowlists),
- a pair of executors: ``test`` (fixtures only) for the gate, ``live`` (broker,
  approval re-checked on every call) for real calls; both fall back to the
  plain executor for tools without ``io.mediated``.

``None`` of this exists unless the deployment turns it on.
"""

from __future__ import annotations

import dataclasses

from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.ports import (
    Approver,
    Clock,
    CredentialBroker,
    IdGen,
    Scrubber,
    ToolExecutor,
    ToolStore,
)
from control_plane.agent.adaptive.system import ExactValueScrubber
from control_plane.agent.adaptive.trust.approvals import (
    ApprovalService,
    LedgerApprover,
)
from control_plane.agent.adaptive.trust.broker import BrokerPolicy
from control_plane.agent.adaptive.trust.executor import MediatedToolExecutor
from control_plane.agent.adaptive.trust.ports import OutcomeLedger, SecretSource
from control_plane.agent.adaptive.trust.writes import WriteGuard
from control_plane.connectors.sandbox.draft import DraftSandbox


class LiveScrubber(Scrubber):
    """Scrubs every value the broker holds, including tokens it minted after
    this scrubber was made (asked afresh on each call)."""

    def __init__(self, broker: CredentialBroker, secrets: SecretSource) -> None:
        self.broker = broker
        self.secrets = secrets

    def scrub(self, text: str) -> str:
        make = getattr(self.broker, "scrubber", None)
        scrubber = make() if make else ExactValueScrubber(self.secrets.all_values())
        return scrubber.scrub(text)


@dataclasses.dataclass
class TrustServices:
    store: ToolStore
    approvals: ApprovalService
    broker: CredentialBroker
    guard: WriteGuard
    draft: DraftSandbox
    secrets: SecretSource
    policy: BrokerPolicy
    ledger: OutcomeLedger
    clock: Clock
    ids: IdGen
    max_requests: int = 12

    def scrubber(self) -> Scrubber:
        return LiveScrubber(self.broker, self.secrets)

    @property
    def approver(self) -> Approver:
        return LedgerApprover(self.store)

    def io_check(self, version: ToolVersion) -> list[Violation]:
        """The deployment-side checks of an external tool's declaration."""
        io = version.io
        found: list[Violation] = []
        spec = None
        if io.credential:
            spec = self.secrets.spec(io.credential)
            if spec is None:
                found.append(
                    Violation(
                        "unknown_credential",
                        f"no credential named {io.credential!r} is configured",
                        f"name one of: {list(self.secrets.names())} (names only; "
                        "values are never shown to you)",
                    )
                )
        for host in io.hosts:
            if host not in self.policy.allowed_hosts:
                found.append(
                    Violation(
                        "host_not_allowlisted",
                        f"host {host!r} is not on this deployment's allowlist",
                        f"allowed hosts: {sorted(self.policy.allowed_hosts)}",
                    )
                )
            if spec is not None and host not in spec.hosts:
                found.append(
                    Violation(
                        "credential_host",
                        f"credential {io.credential!r} may not be sent to {host!r}",
                        f"it is allowed for: {list(spec.hosts)}",
                    )
                )
        return found

    def executors(
        self, scope: Scope, actor: Actor, base: ToolExecutor
    ) -> tuple[ToolExecutor, ToolExecutor]:
        """``(for the gate's tests, for live calls)``."""
        common = dict(
            base=base,
            draft=self.draft,
            scope=scope,
            actor=actor,
            ids=self.ids,
            max_requests=self.max_requests,
        )
        test = MediatedToolExecutor(mode="test", **common)
        live = MediatedToolExecutor(
            mode="live",
            store=self.store,
            broker=self.broker,
            guard=self.guard,
            **common,
        )
        return test, live


__all__ = ["LiveScrubber", "TrustServices"]
