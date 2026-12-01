"""Helpers of the learning tests: services with learning on, finished runs
written into a log the way the runtime plug writes them."""

import json
from types import SimpleNamespace

from control_plane.agent.adaptive.domain.events import (
    Actor,
    Event,
    RunFinished,
    RunStarted,
    ToolCall,
    ToolResult,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.services import LearningServices
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover

SCOPE = Scope("tenant-a", "user-1")


def make_services(clock, ids, sandbox, **learning):
    store = MemoryToolStore(clock)
    config = learning.pop("config", LearningConfig())
    services = AdaptiveServices(
        store=store,
        executor=SandboxToolExecutor(sandbox, clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
    )
    services.learning = LearningServices.build(
        store=store, ids=ids, clock=clock, config=config, **learning
    )
    return services


def context(run_id="run-1", user="user-1"):
    return SimpleNamespace(tenant_id="tenant-a", user_id=user, run_id=run_id)


async def write_run(
    store,
    run_id,
    request,
    steps,
    answer="done: 3 accounts",
    rounds=3,
    reason="done",
    scope=SCOPE,
    skills=(),
):
    """Append one finished run: ``steps`` are ``(call_id, tool, args, output, ok)``."""
    actor = Actor("adaptive", run_id)
    await store.append(
        scope, [Event(f"{run_id}:s", RunStarted("user", request=request))], actor=actor
    )
    for call_id, tool, args, output, ok in steps:
        await store.append(
            scope,
            [
                Event(
                    f"{run_id}:{call_id}:c",
                    ToolCall(call_id=call_id, tool=tool, args=args),
                ),
                Event(
                    f"{run_id}:{call_id}:r",
                    ToolResult(
                        call_id=call_id,
                        ok=ok,
                        summary=output[:200],
                        output=output,
                    ),
                ),
            ],
            actor=actor,
        )
    for name, version in skills:
        from control_plane.agent.adaptive.learning.domain.events import (
            SkillLoadedEvent,
        )

        await store.append(
            scope,
            [
                Event(
                    f"{run_id}:sk:{name}",
                    SkillLoadedEvent(
                        skill=name,
                        version=version.number,
                        hash=version.hash,
                        sections=("*",),
                    ),
                )
            ],
            actor=actor,
        )
    await store.append(
        scope,
        [
            Event(
                f"{run_id}:f",
                RunFinished(reason, answer=answer, rounds=rounds),
            )
        ],
        actor=actor,
    )


def jdump(value):
    return json.dumps(value)
