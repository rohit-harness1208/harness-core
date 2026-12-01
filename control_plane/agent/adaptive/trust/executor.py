"""``ToolExecutor`` for tools that use the mediated channel.

``MediatedToolExecutor`` sends a version with ``io.mediated`` to the
``DraftSandbox`` (no network; one JSON channel) and anything else to the plain
executor, so pure tools keep their path. Two instances exist per turn:

- ``mode="test"``: the gate's declared tests. Replies come from the version's
  own fixtures; there is no broker, no network and no credential in reach.
- ``mode="live"``: a real call. First the ledger must show an approval of this
  exact hash (so a version that was never approved can not run even if it were
  somehow active); then requests go to the broker through ``LiveMediator``.
"""

from __future__ import annotations

import time
from typing import Any, Literal, Mapping, Optional

from control_plane.agent.adaptive.domain.callctx import CURRENT_CALL_ID
from control_plane.agent.adaptive.domain.capability import Capability, op_class_of
from control_plane.agent.adaptive.domain.events import Actor
from control_plane.agent.adaptive.domain.report import (
    ExecError,
    ExecutionResult,
    Limits,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.ports import (
    CallContext,
    CredentialBroker,
    IdGen,
    ToolExecutor,
    ToolStore,
)
from control_plane.agent.adaptive.trust.approvals import is_approved
from control_plane.agent.adaptive.trust.mediator import FixtureMediator, LiveMediator
from control_plane.agent.adaptive.trust.writes import WriteGuard
from control_plane.connectors.sandbox.draft import DraftSandbox


class MediatedToolExecutor(ToolExecutor):
    def __init__(
        self,
        *,
        mode: Literal["test", "live"],
        base: ToolExecutor,
        draft: DraftSandbox,
        scope: Scope,
        actor: Actor,
        ids: IdGen,
        store: Optional[ToolStore] = None,
        broker: Optional[CredentialBroker] = None,
        guard: Optional[WriteGuard] = None,
        max_requests: int = 12,
    ) -> None:
        if mode == "live" and (store is None or broker is None or guard is None):
            raise ValueError("a live executor needs the store, broker and guard")
        self.mode = mode
        self.base = base
        self.draft = draft
        self.scope = scope
        self.actor = actor
        self.ids = ids
        self.store = store
        self.broker = broker
        self.guard = guard
        self.max_requests = max_requests

    async def execute(
        self,
        version: ToolVersion,
        args: Mapping[str, Any],
        ctx: Mapping[str, Any],
        limits: Limits,
    ) -> ExecutionResult:
        if Capability.IO_MEDIATED not in version.capability_set:
            return await self.base.execute(version, args, ctx, limits)
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        decl = version.io
        if self.mode == "test":
            mediate = FixtureMediator(decl)
        else:
            assert self.store and self.broker and self.guard
            if not await is_approved(self.store, self.scope, version):
                return ExecutionResult.failure(
                    ExecError(
                        "policy",
                        f"{version.name!r} v{version.number} has no approval for "
                        f"hash {version.hash[:12]}",
                        hint="it can run only after the required people approve "
                        "exactly this version",
                    )
                )
            call_id = CURRENT_CALL_ID.get() or self.ids.new_id()
            mediate = LiveMediator(
                decl=decl,
                broker=self.broker,
                guard=self.guard,
                ctx=CallContext(
                    scope=self.scope,
                    run_id=self.actor.run_id,
                    principal=self.scope.user_id,
                    actor=self.actor,
                    call_id=call_id,
                    tool=version.name,
                    version_hash=version.hash,
                    op_class=op_class_of(version.capability_set).value,
                ),
            )
        result = await self.draft.run(
            mode="invoke",
            files={"main.py": version.code},
            operation=None,
            args=dict(args),
            mediate=mediate,
            timeout_s=limits.timeout_s,
            max_requests=self.max_requests,
            ctx=dict(ctx),
        )
        if result.timed_out:
            return ExecutionResult.failure(
                ExecError(
                    "timeout",
                    result.error,
                    hint=f"the run exceeded {limits.timeout_s:g}s; make it faster",
                ),
                elapsed(),
            )
        if not result.ok:
            kind = "sandbox" if "unavailable" in result.error else "exception"
            return ExecutionResult.failure(
                ExecError(kind, result.error[:600]), elapsed()
            )
        output = result.output
        if (
            not isinstance(output, dict)
            or not isinstance(output.get("context"), str)
            or set(output) - {"context", "extra_kwargs"}
            or not isinstance(output.get("extra_kwargs", {}), dict)
        ):
            return ExecutionResult.failure(
                ExecError(
                    "bad_output",
                    "run must return {'context': str, 'extra_kwargs': dict}",
                ),
                elapsed(),
            )
        return ExecutionResult(
            ok=True,
            context=output["context"],
            extra_kwargs=output.get("extra_kwargs", {}),
            duration_ms=elapsed(),
        )


__all__ = ["MediatedToolExecutor"]
