"""The adaptive add-on as the ``deep_agent`` runtime plugs it in: what is on and off, what
deepagents' own tools can and cannot do, and how the config turns it on."""

import pytest
from conftest import add_spec
from test_adaptive_runtime import Prompt, make_context, run_turn, tool_replies

from control_plane.agent.adaptive.addon import AdaptiveAddon
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.kernel import AgentKernel
from control_plane.agent.runtime.deep_agent import DeepAgent
from control_plane.sdk.testing import ScriptedAdaptiveRuntime
from control_plane.tenancy.domain.client_config import AdaptiveConfig
from control_plane.tenancy.services.client_config import load_client_config

pytest.importorskip("deepagents")


def ctx_for(run_id):
    return make_context(run_id=run_id)


@pytest.fixture
def agent(services):
    return ScriptedAdaptiveRuntime(services=services)


class TestWhatDeepAgentsOwnToolsCanDo:
    async def test_they_cannot_run_anything_on_the_host(self, agent):
        """Its file tools work on a virtual in-memory filesystem and ``execute`` is not
        offered; a model that calls it anyway gets an error (the sandbox, behind the
        gate, is the only place agent-written code runs)."""
        model = ScriptedModel(
            [call("execute", {"command": "echo HOST_RAN"}, "c1"), say("ok")]
        )
        _, _, new = await run_turn(agent, model)
        reply = tool_replies(new)[0]
        assert "not available" in str(reply) and "HOST_RAN" not in str(reply)

    async def test_the_gate_still_refuses_unsafe_code(self, agent):
        bad = add_spec(
            code="import os\ndef run(args, ctx):\n    return {'context': 'x'}"
        )
        model = ScriptedModel([call("tool", bad, "c1"), say("refused")])
        _, _, new = await run_turn(agent, model)
        assert tool_replies(new)[0]["ok"] is False


class TestApprovals:
    """``adaptive.approvals.new_tools: person``: a person approves every tool first."""

    async def test_a_person_approves_a_tool_before_it_is_live(self):
        import json

        from adaptive_trust_world import build_world

        world = await build_world()
        try:
            config = AdaptiveConfig(
                enabled=True, approvals={"policy": "ask", "new_tools": "person"}
            )
            agent = ScriptedAdaptiveRuntime(world.services, config=config)
            model = ScriptedModel(
                [
                    call("tool", add_spec(), "c1"),
                    call("add_numbers", {"a": 1, "b": 2}, "c2"),
                    say("it waits"),
                ]
            )
            _, _, new = await run_turn(agent, model)
            created, early = tool_replies(new)
            assert created["tool"]["status"] == "pending_approval"
            assert "cannot approve" in created["note"]
            assert early["error"]["code"] == "unknown_tool"  # not live yet

            await world.approve(created["approval"]["id"], "alice")  # a person, by hash

            later = ScriptedModel(
                [call("add_numbers", {"a": 4, "b": 5}, "c3"), say("9")]
            )
            _, _, new = await run_turn(agent, later, ctx_for("run-2"))
            assert tool_replies(new) == ["9"]
            assert json.dumps(created)  # the reply stayed plain data
        finally:
            await world.stop()

    def test_a_person_approving_each_tool_is_the_default(self):
        approvals = AdaptiveConfig(enabled=True).approvals
        assert (approvals.policy, approvals.new_tools) == ("ask", "person")

    def test_startup_fails_without_the_trust_layer_unless_nobody_is_asked(self):
        from control_plane.config import Settings, override_settings

        off = Settings(
            deployment={"ENVIRONMENT": "test", "TENANT_NAME": "acme"},
            adaptive_trust={"ADAPTIVE_TRUST_ENABLED": False},
        )
        with override_settings(off):
            asks = AdaptiveConfig(enabled=True)  # the defaults ask a person
            with pytest.raises(RuntimeError, match="trust layer is off"):
                AgentKernel({"agent_runtime": "deep_agent"}, adaptive=asks).check()
            quiet = AdaptiveConfig(
                enabled=True, approvals={"policy": "deny", "new_tools": "auto"}
            )
            AgentKernel({"agent_runtime": "deep_agent"}, adaptive=quiet).check()

    async def test_without_the_trust_layer_it_refuses_to_start(self, services):
        config = AdaptiveConfig(enabled=True, approvals={"new_tools": "person"})
        with pytest.raises(RuntimeError, match="trust layer"):
            _ = ScriptedAdaptiveRuntime(services, config=config).services

    def test_deny_refuses_risky_capabilities_and_person_asks_for_every_tool(self):
        from control_plane.agent.adaptive.domain.capability import OpClass
        from control_plane.agent.adaptive.domain.policy import (
            Effect,
            PolicyEngine,
            Subject,
            rules_for,
        )

        def effect(policy, new_tools, capability):
            engine = PolicyEngine(rules_for(policy, new_tools))
            return engine.evaluate(Subject(capability, OpClass.READ)).effect

        assert effect("ask", "auto", "compute") is Effect.ALLOW
        assert effect("ask", "auto", "io.mediated") is Effect.ASK
        assert effect("deny", "auto", "io.mediated") is Effect.DENY
        assert effect("ask", "person", "compute") is Effect.ASK
        assert effect("ask", "person", "ui.html") is Effect.ASK


class TestOnAndOff:
    def test_off_the_runtime_is_the_plain_deep_agent(self):
        kernel = AgentKernel({"agent_runtime": "deep_agent"})
        assert kernel.addons == ()
        assert isinstance(kernel.runtime, DeepAgent) and kernel.runtime.addons == ()

    def test_on_the_same_runtime_carries_the_add_on(self):
        kernel = AgentKernel(
            {"agent_runtime": "deep_agent"}, adaptive=AdaptiveConfig(enabled=True)
        )
        assert type(kernel.runtime) is DeepAgent  # one agent, not a second runtime
        assert [type(a) for a in kernel.runtime.addons] == [AdaptiveAddon]

    async def test_with_no_add_on_the_model_has_no_tool_meta_tool(self):
        from test_adaptive_runtime import Prompt, make_context

        model = ScriptedModel([say("hi")])
        items = [i async for i in DeepAgent().run(model, [], Prompt(), make_context())]
        assert items and "tool" not in {n for b in model.binds for n in b}

    def test_adaptive_true_in_yaml_is_the_shorthand(self):
        base = load_client_config("clienta").model_dump()
        cls = type(load_client_config("clienta"))
        on = cls.model_validate(
            {**base, "agent_runtime": "deep_agent", "adaptive": True}
        )
        assert on.adaptive.enabled and on.adaptive_enabled
        off = cls.model_validate({**base, "agent_runtime": "deep_agent"})
        assert not off.adaptive_enabled


class TestTheStatusLineStartsBeforeTheTurnExists:
    """The narrator starts at the very top of ``begin_turn``, so its first line can be ready before the
    turn that carries it has been built. That must reach the stream, not break the turn."""

    async def test_a_line_written_before_the_turn_was_built_reaches_the_stream(
        self, services
    ):
        import asyncio
        from types import SimpleNamespace

        from control_plane.agent.adaptive.status import StatusNarrator

        class Writer:
            async def json(self, **kw):
                if "gathering" in kw["schema"]["properties"]:
                    return SimpleNamespace(
                        data={
                            "gathering": "Looking it up",
                            "changing": "",
                            "building": "",
                        }
                    )
                return SimpleNamespace(data={"line": "Checking your top prescribers"})

        addon = AdaptiveAddon(
            AdaptiveConfig(
                enabled=True,
                status="llm",
                approvals={"policy": "deny", "new_tools": "auto"},
            ),
            services=services,
            status_factory=lambda model, emit: StatusNarrator(model, emit, min_gap_s=0),
        )
        addon._status_model = lambda: Writer()
        seeds = addon._ensure_seeds

        async def slow_seeds(tenant_id):
            # the rest of the set-up takes a while: the narrator's first line is ready long before the turn
            await asyncio.sleep(0.3)
            return await seeds(tenant_id)

        addon._ensure_seeds = slow_seeds
        runtime = DeepAgent(addons=[addon])
        ctx = make_context(run_id="run-status")
        items = [
            item
            async for item in runtime.run(
                ScriptedModel([say("Priya leads.")]), [], Prompt(), ctx
            )
        ]
        assert items[-1].__class__.__name__ == "RunFinished"
        lines = [
            i
            for i in items
            if isinstance(i, dict) and i.get("event_type") == "adaptive_status"
        ]
        assert [line["text"] for line in lines] == ["Checking your top prescribers"]
        assert (
            lines[0]["session_id"] == "s1" and lines[0]["run_id"] == "run-status"
        )  # stamped by the built turn
