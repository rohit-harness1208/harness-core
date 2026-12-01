"""The runtime attaches the curator to a learner and runs it on a cadence."""

from types import SimpleNamespace

import pytest

from control_plane.agent.runtime import adaptive_learning


def test_no_learner_means_no_curator(clock, ids, sandbox):
    from adaptive_learning_support import make_services

    services = make_services(clock, ids, sandbox)  # learning on, no learner model
    adaptive_learning.attach_curator(services, object())
    assert services.learning.curator is None


def test_a_learner_gets_a_curator_that_writes_through_the_scopes_forge(
    clock, ids, sandbox
):
    from adaptive_learning_support import SCOPE, make_services

    from control_plane.agent.adaptive.learning.testing import ScriptedLearner

    model = ScriptedLearner({})
    services = make_services(clock, ids, sandbox, model=model)
    adaptive_learning.attach_curator(services, model)
    curator = services.learning.curator
    assert curator is not None
    forge = curator.forge_for(SCOPE)
    assert callable(forge.handle) and forge.scope == SCOPE


@pytest.mark.asyncio
async def test_the_curator_runs_every_n_finished_runs_after_the_learner():
    import asyncio
    from unittest.mock import AsyncMock

    from control_plane.agent.adaptive.domain.scope import Scope

    order = []
    learner = SimpleNamespace(
        run_pass=AsyncMock(side_effect=lambda s: order.append("learn"))
    )
    curator = SimpleNamespace(
        run=AsyncMock(
            side_effect=lambda s: (
                order.append("curate")
                or SimpleNamespace(tools=5, count=lambda status: 0)
            )
        )
    )
    services = SimpleNamespace(learner=learner, curator=curator)
    run = adaptive_learning._inline_pass(services, every=3)
    for n in range(1, 7):
        await run(Scope("t", "u"), f"run-{n}")
        await asyncio.sleep(0.01)
    assert learner.run_pass.await_count == 6
    assert curator.run.await_count == 2  # after the 3rd and the 6th run
    assert order == [
        "learn",
        "learn",
        "learn",
        "curate",
        "learn",
        "learn",
        "learn",
        "curate",
    ]
