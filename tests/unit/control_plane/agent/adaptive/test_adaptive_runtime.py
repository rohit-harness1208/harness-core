"""The adaptive add-on on the ``deep_agent`` runtime end to end with a SCRIPTED model (no
network): create a tool, call it next round, mutate it (v2), roll back, a failing test
is rejected, a forbidden capability is refused, an html card flows through the card
events, and the kernel builds the add-on from the client's config."""

import json

import pytest
from conftest import add_spec  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage

from control_plane.agent.adaptive.domain.events import RunFinished as RunFinishedEvent
from control_plane.agent.adaptive.prompt import AdaptivePrompt, compose, fragment
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.kernel import AgentKernel
from control_plane.agent.runtime.base import AgentRuntime, RunFinished, TurnTimer
from control_plane.agent.streaming import card_events
from control_plane.prompts.base import RenderedPrompt
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

V2_CODE = "def run(args, ctx):\n    return {'context': str(args['a'] + args['b'] + args.get('c', 0))}\n"
V2_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer"},
        "c": {"type": "integer", "default": 0},
    },
    "required": ["a", "b"],
}
CARD_CODE = (
    "def run(args, ctx):\n"
    "    html = '<div style=\"color: var(--color-fg)\">' + args['title'] + '</div>'\n"
    "    return {'context': 'card shown', 'extra_kwargs': {'html_card': html}}\n"
)
CARD_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
}
DESIGN = {
    "design_system": {
        "tokens": {"color-fg": "#111", "space-2": "8px"},
        "components": ["Card"],
    }
}


class Prompt:
    def message(self):
        return SystemMessage("Base prompt.")

    def for_model(self):
        return RenderedPrompt(text="Base prompt.", variant="test")


def make_context(**overrides):
    fields = dict(
        tenant_id="tenant-a",
        user_id="user-1",
        session_id="s1",
        run_id="run-1",
        provider_user_id="rep-1",
    )
    fields.update(overrides)
    ctx = build_context(RunRequest(message=None, **fields))
    ctx.messages = [HumanMessage("do it", id="h1")]
    ctx.timer = TurnTimer(ctx)
    return ctx


async def run_turn(agent, model, ctx=None, tools=()):
    ctx = ctx or make_context()
    items = [item async for item in agent.run(model, list(tools), Prompt(), ctx)]
    assert isinstance(items[-1], RunFinished)
    new = items[-1].messages[len(ctx.messages) :]
    return ctx, items, new


def distinct(binds):
    """What the model could call, one entry per CHANGE: the deep agent binds its tools on
    every model call, so a run of equal lists is the same view."""
    return [b for i, b in enumerate(binds) if i == 0 or b != binds[i - 1]]


def tool_replies(messages):
    return [
        json.loads(m["data"]["content"])
        if m["data"]["content"].startswith("{")
        else m["data"]["content"]
        for m in messages
        if m["type"] == "tool"
    ]


@pytest.fixture
def agent(services):
    return AdaptiveAgent(services=services)


class TestTheLoop:
    async def test_create_call_mutate_rollback(self, agent, services):
        model = ScriptedModel(
            [
                call("tool", add_spec(), "c1"),
                call("add_numbers", {"a": 2, "b": 3}, "c2"),
                call(
                    "tool",
                    {
                        "op": "update",
                        "name": "add_numbers",
                        "args_schema": V2_SCHEMA,
                        "code": V2_CODE,
                        "tests": [
                            {
                                "name": "three",
                                "args": {"a": 1, "b": 2, "c": 4},
                                "expect": {"context": "7"},
                            }
                        ],
                        "reason": "optional third addend",
                    },
                    "c3",
                ),
                call("add_numbers", {"a": 1, "b": 2, "c": 4}, "c4"),
                call("tool", {"op": "rollback", "name": "add_numbers"}, "c5"),
                call("add_numbers", {"a": 1, "b": 2}, "c6"),
                say("done"),
            ]
        )
        ctx, items, new = await run_turn(agent, model)
        replies = tool_replies(new)
        assert replies[0]["ok"] and replies[0]["tool"]["version"] == 1
        assert replies[1] == "5"  # created in round 1, called in round 2
        assert (
            replies[2]["ok"]
            and replies[2]["tool"]["version"] == 2
            and replies[2]["replaced"] == 1
        )
        assert replies[3] == "7"  # the v2 behaviour, through the new parameter
        assert replies[4]["ok"] and replies[4]["tool"]["version"] == 1
        assert replies[5] == "3"
        record = (await services.store.load(agent_scope(ctx))).records["add_numbers"]
        assert [e.status.value for e in record.entries] == ["active", "deprecated"]
        assert items[-1].messages[-1]["data"]["content"] == "done"

    async def test_the_model_sees_a_new_tool_only_after_it_is_created(self, agent):
        model = ScriptedModel(
            [
                call("tool", {"op": "list"}, "c1"),
                call("tool", add_spec(), "c2"),
                call("add_numbers", {"a": 1, "b": 1}, "c3"),
                call("add_numbers", {"a": 2, "b": 2}, "c4"),
                say("ok"),
            ]
        )
        await run_turn(agent, model)
        # what the model could call at each model call, deepagents' own tools left out
        ours = [[n for n in b if n in {"tool", "add_numbers"}] for b in model.binds]
        distinct = [b for i, b in enumerate(ours) if i == 0 or b != ours[i - 1]]
        assert distinct == [
            ["tool"],
            ["tool", "add_numbers"],
        ]  # list, create, then calls

    async def test_a_failing_declared_test_is_rejected_and_nothing_is_callable(
        self, agent
    ):
        bad = add_spec(
            tests=[
                {"name": "wrong", "args": {"a": 1, "b": 2}, "expect": {"context": "99"}}
            ]
        )
        model = ScriptedModel(
            [
                call("tool", bad, "c1"),
                call("add_numbers", {"a": 1, "b": 2}, "c2"),
                say("ok"),
            ]
        )
        _, _, new = await run_turn(agent, model)
        first, second = tool_replies(new)
        assert first["error"]["code"] == "gate_rejected" and "wrong" in json.dumps(
            first["error"]["tests"]
        )
        assert (
            second["error"]["code"] == "unknown_tool"
            and "tool(op='list')" in second["error"]["hint"]
        )
        assert distinct(model.binds) == [["tool"]]

    async def test_a_forbidden_capability_is_refused(self, agent):
        model = ScriptedModel(
            [call("tool", add_spec(capabilities=["write.external"]), "c1"), say("ok")]
        )
        _, _, new = await run_turn(agent, model)
        violation = tool_replies(new)[0]["error"]["violations"][0]
        assert (
            violation["rule"] == "capability_refused"
            and "not enabled" in violation["message"]
        )

    async def test_a_model_fixes_its_tool_from_the_error(self, agent):
        broken = add_spec(code="import os\n" + add_spec()["code"])
        model = ScriptedModel(
            [
                call("tool", broken, "c1"),
                lambda messages: call("tool", add_spec(), "c2"),
                call("add_numbers", {"a": 4, "b": 4}, "c3"),
                say("ok"),
            ]
        )
        _, _, new = await run_turn(agent, model)
        assert tool_replies(new)[0]["error"]["violations"][0]["rule"] == "import"
        assert tool_replies(new)[1]["ok"] and tool_replies(new)[2] == "8"

    async def test_catalog_persists_across_turns(self, agent):
        await run_turn(
            agent, ScriptedModel([call("tool", add_spec(), "c1"), say("ok")])
        )
        model = ScriptedModel([call("add_numbers", {"a": 5, "b": 6}, "c1"), say("ok")])
        _, _, new = await run_turn(agent, model, make_context(run_id="run-2"))
        assert tool_replies(new) == ["11"]
        assert distinct(model.binds) == [["tool", "add_numbers"]]

    async def test_another_user_starts_empty(self, agent):
        await run_turn(
            agent, ScriptedModel([call("tool", add_spec(), "c1"), say("ok")])
        )
        model = ScriptedModel([say("ok")])
        await run_turn(agent, model, make_context(user_id="user-2"))
        assert distinct(model.binds) == [["tool"]]

    async def test_session_tools_stay_and_come_before_created_ones(self, agent):
        from control_plane.agent.tools.base import BaseTool

        class Echo(BaseTool):
            name = "session_echo"

            async def run(self, args, config=None):
                return {"context": "echo", "extra_kwargs": {}}

        model = ScriptedModel(
            [call("tool", add_spec(), "c1"), call("session_echo", {}, "c2"), say("ok")]
        )
        _, _, new = await run_turn(agent, model, tools=[Echo()])
        assert distinct(model.binds) == [
            ["session_echo", "tool"],
            ["session_echo", "tool", "add_numbers"],
        ]
        assert tool_replies(new)[1] == "echo"

    async def test_a_hallucinated_tool_does_not_fail_the_turn(self, agent):
        model = ScriptedModel([call("no_such_tool", {}, "c1"), say("sorry")])
        _, items, new = await run_turn(agent, model)
        assert tool_replies(new)[0]["error"]["code"] == "unknown_tool"
        assert items[-1].messages[-1]["data"]["content"] == "sorry"

    async def test_the_log_records_the_whole_turn(self, agent, services):
        ctx, _, _ = await run_turn(
            agent,
            ScriptedModel(
                [
                    call("tool", add_spec(), "c1"),
                    call("add_numbers", {"a": 1, "b": 2}, "c2"),
                    say("ok"),
                ]
            ),
        )
        log = await services.store.read_log(agent_scope(ctx))
        types = [e.type for e in log]
        assert types[0] == "run_started" and types[-1] == "run_finished"
        assert types.count("tool_version") == 3 and "tool_tested" in types
        assert types.index("tool_call") > types.index("tool_version")
        assert {e.run_id for e in log} == {"run-1"} and {e.principal for e in log} == {
            "user-1"
        }
        assert log[-1].body == RunFinishedEvent("done")

    async def test_run_finished_records_an_error(self, services):
        agent = AdaptiveAgent(services=services)
        ctx = make_context()
        with pytest.raises(AssertionError):  # the scripted model has no step to give
            [i async for i in agent.run(ScriptedModel([]), [], Prompt(), ctx)]
        log = await services.store.read_log(agent_scope(ctx))
        assert log[-1].body == RunFinishedEvent("error")


def agent_scope(ctx):
    from control_plane.agent.adaptive.domain.scope import Scope

    return Scope(ctx.tenant_id, ctx.user_id)


class TestCardsAndDesign:
    CARD = add_spec(
        name="show_card",
        description="Show a titled card.",
        args_schema=CARD_SCHEMA,
        code=CARD_CODE,
        capabilities=["ui.html"],
        tests=[
            {
                "name": "renders",
                "args": {"title": "Hi"},
                "expect": {"contains": "card shown"},
            }
        ],
    )

    async def test_an_html_card_flows_through_card_events(self, agent):
        ctx = make_context(session_metadata=DESIGN)
        model = ScriptedModel(
            [
                call("tool", self.CARD, "c1"),
                call("show_card", {"title": "Q3 plan"}, "c2"),
                say("shown"),
            ]
        )
        _, _, new = await run_turn(agent, model, ctx)
        events = card_events(new, "s1", "run-1")
        assert [e["event_type"] for e in events] == ["html_card"]
        assert (
            events[0]["content"] == '<div style="color: var(--color-fg)">Q3 plan</div>'
        )

    async def test_design_tokens_are_enforced_at_creation(self, agent):
        ctx = make_context(session_metadata=DESIGN)
        raw = dict(self.CARD, code=CARD_CODE.replace("var(--color-fg)", "#ff00ff"))
        model = ScriptedModel([call("tool", raw, "c1"), say("ok")])
        _, _, new = await run_turn(agent, model, ctx)
        failed = tool_replies(new)[0]["error"]["tests"][0]["message"]
        assert "design_literal" in failed or "raw color" in failed

    async def test_unknown_token_is_refused_with_the_known_ones(self, agent):
        ctx = make_context(session_metadata=DESIGN)
        raw = dict(self.CARD, code=CARD_CODE.replace("--color-fg", "--brand-pink"))
        _, _, new = await run_turn(
            agent, ScriptedModel([call("tool", raw, "c1"), say("ok")]), ctx
        )
        message = tool_replies(new)[0]["error"]["tests"][0]["message"]
        assert "brand-pink" in message and "color-fg" in message

    async def test_a_card_without_the_capability_is_refused(self, agent):
        raw = dict(self.CARD, capabilities=[])
        _, _, new = await run_turn(
            agent, ScriptedModel([call("tool", raw, "c1"), say("ok")])
        )
        assert "html_card" in tool_replies(new)[0]["error"]["tests"][0]["message"]

    async def test_script_in_a_card_is_refused(self, agent):
        raw = dict(self.CARD, code=CARD_CODE.replace("<div", "<script>x</script><div"))
        _, _, new = await run_turn(
            agent, ScriptedModel([call("tool", raw, "c1"), say("ok")])
        )
        assert "scripts" in tool_replies(new)[0]["error"]["tests"][0]["message"]

    async def test_a_card_that_breaks_at_call_time_never_reaches_the_ui(self, agent):
        ctx = make_context(session_metadata=DESIGN)
        script_tool = CARD_CODE.replace("args['title']", "args['title']").replace(
            "'</div>'",
            "'</div>' + ('<script>x</script>' if len(args['title']) > 20 else '')",
        )
        raw = dict(self.CARD, code=script_tool)
        model = ScriptedModel(
            [
                call("tool", raw, "c1"),
                call("show_card", {"title": "t" * 30}, "c2"),
                say("ok"),
            ]
        )
        _, _, new = await run_turn(agent, model, ctx)
        assert tool_replies(new)[1]["error"]["kind"] == "policy"
        assert card_events(new, "s1", "run-1") == []


class TestPromptAndPorts:
    def test_the_fragment_teaches_the_proven_rules(self):
        text = fragment()
        for phrase in (
            "Look first",
            "Reuse before creating",
            "in place",
            "tokens",
            "UTC",
            "tests",
            "rollback",
        ):
            assert phrase.lower() in text.lower(), phrase
        assert (
            "never create a second tool" in text.lower()
            or "Never create a second tool" in text
        )

    def test_compose_adds_the_design_block_or_says_there_is_none(self):
        from control_plane.agent.adaptive.design import DesignSystem

        system = DesignSystem.from_metadata(DESIGN)
        assert "var(--color-fg)" in compose("Base.", system) and compose(
            "Base.", system
        ).startswith("Base.")
        assert "No design system was supplied" in compose("Base.", None)

    async def test_the_model_sees_the_composed_prompt_once_per_turn(self, agent):
        model = ScriptedModel([call("tool", {"op": "list"}, "c1"), say("ok")])
        await run_turn(agent, model, make_context(session_metadata=DESIGN))
        assert all(
            "Base prompt." in p and "`tool` meta-tool" in p and "var(--space-2)" in p
            for p in model.system_prompts
        )
        assert len(model.system_prompts) == 2

    def test_adaptive_prompt_delegates_for_model(self):
        prompt = AdaptivePrompt(Prompt())
        assert prompt.for_model().variant == "test" and prompt.message() is not None

    def test_the_kernel_builds_the_add_on_from_the_config(self):
        from control_plane.agent.adaptive.addon import AdaptiveAddon
        from control_plane.agent.runtime.deep_agent import DeepAgent
        from control_plane.tenancy.domain.client_config import AdaptiveConfig

        kernel = AgentKernel(
            {"agent_runtime": "deep_agent"}, adaptive=AdaptiveConfig(enabled=True)
        ).check()
        assert isinstance(kernel.runtime, DeepAgent) and isinstance(
            kernel.runtime, AgentRuntime
        )
        assert [type(a) for a in kernel.runtime.addons] == [AdaptiveAddon]

    def test_the_add_on_needs_the_deep_agent_runtime(self):
        from control_plane.agent.kernel import UnknownPlugin
        from control_plane.tenancy.domain.client_config import AdaptiveConfig

        with pytest.raises(UnknownPlugin):
            AgentKernel(
                {"agent_runtime": "langgraph_agent"},
                adaptive=AdaptiveConfig(enabled=True),
            )

    async def test_round_budget_is_per_user_turn(self, services):
        from control_plane.agent.tools.runner import ToolRunner

        agent = AdaptiveAgent(services=services, max_rounds=5)
        ctx = make_context()
        turn = await agent.addon.begin_turn(ctx, [], ToolRunner(), None, Prompt())
        config = turn.configure(ctx.run_config)
        assert (
            config["recursion_limit"] == 11
            and config["configurable"] == ctx.run_config["configurable"]
        )

    async def test_default_services_use_the_kernel_sandbox(self):
        from control_plane.agent.runtime.adaptive_wiring import default_services

        services = default_services()
        assert services.writes and services.artifacts is not None
