"""Learning wired into the real loop with a scripted model: traces in the log,
the skill tool and the prompt (frozen core, prefetch at the end), the hook, and
learning off by default."""

import json

import pytest
from adaptive_learning_support import SCOPE, make_services
from langchain_core.messages import HumanMessage, SystemMessage

from control_plane.agent.adaptive.domain.events import RunFinished as RunFinishedEvent
from control_plane.agent.adaptive.domain.events import RunStarted, ToolCall, ToolResult
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.digest import digests
from control_plane.agent.adaptive.learning.domain.skill import SkillState
from control_plane.agent.adaptive.system import SystemClock  # noqa: F401
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec
from control_plane.prompts.base import RenderedPrompt
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent

BODY = (
    "## When this applies\nFinding one account.\n\n"
    "## Procedure\nUse crm_search with the exact legal_name.\n"
)


class Prompt:
    def message(self):
        return SystemMessage("Base prompt.")

    def for_model(self):
        return RenderedPrompt(text="Base prompt.", variant="test")


class CrmSearch(BaseTool):
    name = "crm_search"
    spec = ToolSpec(
        "crm_search",
        "Find an account.",
        args_schema={
            "type": "object",
            "properties": {"legal_name": {"type": "string"}},
            "required": ["legal_name"],
        },
    )

    async def run(self, args, config=None):
        return {
            "context": json.dumps({"id": "A-17", "name": args["legal_name"]}),
            "extra_kwargs": {},
        }


def ctx_for(text="find the crm account Acme by name"):
    ctx = build_context(
        RunRequest(
            message=None,
            tenant_id="tenant-a",
            user_id="user-1",
            session_id="s1",
            run_id="run-1",
            provider_user_id="rep-1",
        )
    )
    ctx.messages = [HumanMessage(text, id="h1")]
    ctx.timer = TurnTimer(ctx)
    return ctx


async def run_turn(agent, model, ctx):
    items = [i async for i in agent.run(model, [CrmSearch()], Prompt(), ctx)]
    assert isinstance(items[-1], RunFinished)
    return items


@pytest.fixture
def learned(clock, ids, sandbox):
    return make_services(clock, ids, sandbox, config=LearningConfig(prefetch="load"))


async def add_skill(services):
    skills = services.learning.skills
    v = await skills.propose(
        SCOPE,
        name="account-lookup",
        description="How to find an account by name.",
        when_to_use="the user names a crm account",
        tags=["crm", "account"],
        body=BODY,
        by="learner",
    )
    await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate:promotion-v1")
    return v


class TestTracesAndSkills:
    async def test_a_run_leaves_a_trace_the_learner_can_read(self, learned):
        agent = AdaptiveAgent(services=learned)
        model = ScriptedModel(
            [
                call("crm_search", {"legal_name": "Acme Corporation"}, "c1"),
                say("Acme is account A-17"),
            ]
        )
        await run_turn(agent, model, ctx_for())
        run = digests(await learned.store.read_log(SCOPE))["run-1"]
        assert run.finished and run.reason == "done"
        assert run.request == "find the crm account Acme by name"
        assert run.answer == "Acme is account A-17" and run.rounds == 2
        step = run.steps[0]
        assert step.tool == "crm_search" and step.args == {
            "legal_name": "Acme Corporation"
        }
        assert step.ok and "A-17" in step.output

    async def test_learning_is_off_by_default(self, services):
        agent = AdaptiveAgent(services=services)
        model = ScriptedModel(
            [call("crm_search", {"legal_name": "x"}, "c1"), say("ok")]
        )
        await run_turn(agent, model, ctx_for())
        log = await services.store.read_log(SCOPE)
        started = next(e for e in log if e.type == RunStarted.TYPE).body
        assert started.request == ""
        assert not [e for e in log if e.type == ToolCall.TYPE]  # nothing is traced
        assert "skill" not in model.binds[0] and len(model.binds[0]) == 2
        assert "# Skills" not in model.system_prompts[0]

    async def test_the_model_finds_and_reads_a_skill_and_its_load_is_recorded(
        self, learned
    ):
        v = await add_skill(learned)
        agent = AdaptiveAgent(services=learned)
        model = ScriptedModel(
            [
                call("skill", {"op": "search", "query": "crm account name"}, "c1"),
                call("skill", {"op": "read", "name": "account-lookup"}, "c2"),
                say("ok"),
            ]
        )
        ctx = ctx_for("please help with something else entirely")
        await run_turn(agent, model, ctx)
        assert "skill" in model.binds[0]
        run = digests(await learned.store.read_log(SCOPE))["run-1"]
        assert run.skills == {"account-lookup": v.hash}
        assert run.steps == [] and run.rounds == 3  # skill lookups are not task steps

    async def test_a_matching_request_gets_the_skill_at_the_end_of_the_prompt(
        self, learned
    ):
        await add_skill(learned)
        agent = AdaptiveAgent(services=learned)
        model = ScriptedModel([say("ok")])
        await run_turn(agent, model, ctx_for())
        prompt = model.system_prompts[0]
        assert "Skills relevant to this request" in prompt
        assert prompt.index("# Skills\n") < prompt.index(
            "Skills relevant to this request"
        )
        assert prompt.rstrip().endswith("==="), (
            "the skill is a closed data block at the end"
        )
        assert "Use crm_search with the exact legal_name." in prompt

    async def test_the_stable_prefix_is_identical_across_requests(self, learned):
        await add_skill(learned)
        prompts = []
        for text in ("find the crm account Acme by name", "tell me a joke"):
            agent = AdaptiveAgent(services=learned)
            model = ScriptedModel([say("ok")])
            await run_turn(agent, model, ctx_for(text))
            prompts.append(model.system_prompts[0])
        marker = "# Skills relevant to this request"
        assert marker in prompts[0] and marker not in prompts[1]
        assert prompts[0].split(marker)[0].rstrip() == prompts[1].rstrip()

    async def test_the_skill_name_is_reserved_and_the_hook_runs_after_a_run(
        self, learned
    ):
        seen = []

        async def hook(scope, run_id):
            seen.append((scope.key, run_id))

        learned.learning.on_run_finished = hook
        agent = AdaptiveAgent(services=learned)
        model = ScriptedModel(
            [
                call(
                    "tool",
                    {
                        "op": "create",
                        "name": "skill",
                        "description": "x",
                        "args_schema": {"type": "object", "properties": {}},
                        "code": "def run(args, ctx):\n    return {'context': 'x'}\n",
                        "tests": [
                            {"name": "t", "args": {}, "expect": {"context": "x"}}
                        ],
                    },
                    "c1",
                ),
                say("ok"),
            ]
        )
        await run_turn(agent, model, ctx_for())
        assert seen == [("tenant-a/user-1", "run-1")]
        log = await learned.store.read_log(SCOPE)
        assert not any(e.type == "tool_version" for e in log)  # the create was refused
        run = digests(log)["run-1"]
        assert run.steps[0].tool == "tool" and '"ok":false' in run.steps[
            0
        ].output.replace(" ", "")

    async def test_a_failing_hook_never_fails_the_turn(self, learned):
        async def boom(scope, run_id):
            raise RuntimeError("queue down")

        learned.learning.on_run_finished = boom
        agent = AdaptiveAgent(services=learned)
        await run_turn(agent, ScriptedModel([say("ok")]), ctx_for())
        events = [e.type for e in await learned.store.read_log(SCOPE)]
        assert RunFinishedEvent.TYPE in events and ToolResult.TYPE not in events


class TestTracedTool:
    """The wrapper that puts the session's own tools into the log."""

    def make(self, store, ids, capture=True, tool=None):
        from control_plane.agent.adaptive.domain.events import Actor
        from control_plane.agent.adaptive.learning.tool import TracedTool
        from control_plane.agent.adaptive.recorder import Recorder

        recorder = Recorder(store, SCOPE, Actor("adaptive", "r1"), ids, capture=capture)
        return TracedTool(tool or CrmSearch(), recorder), recorder

    async def test_it_is_transparent_to_the_model_and_the_injector(self, clock, ids):
        from control_plane.agent.adaptive.store import MemoryToolStore

        traced, _ = self.make(MemoryToolStore(clock), ids)
        inner = CrmSearch()
        assert traced.name == inner.name and traced.spec is inner.spec
        assert traced.needs == inner.needs and traced.requires == inner.requires

    async def test_the_call_is_recorded_before_it_runs_and_no_record_means_no_run(
        self, clock, ids
    ):
        from control_plane.agent.adaptive.store import MemoryToolStore
        from control_plane.agent.adaptive.testing import FaultyStore

        ran = []

        class Spy(CrmSearch):
            async def run(self, args, config=None):
                ran.append(args)
                return await super().run(args, config)

        store = FaultyStore(MemoryToolStore(clock), lambda events: True)
        traced, _ = self.make(store, ids, tool=Spy())
        out = await traced.run({"legal_name": "Acme"}, None)
        assert not ran and "not_recorded" in out["context"]

    async def test_arguments_the_injector_added_are_never_logged(self, clock, ids):
        from control_plane.agent.adaptive.store import MemoryToolStore

        store = MemoryToolStore(clock)
        traced, _ = self.make(store, ids)
        await traced.run({"legal_name": "Acme", "_ctx_user": "user-1"}, None)
        call_event = next(
            e.body for e in await store.read_log(SCOPE) if e.type == ToolCall.TYPE
        )
        assert call_event.args == {"legal_name": "Acme"}

    async def test_a_tool_that_raises_is_recorded_as_failed_and_still_raises(
        self, clock, ids
    ):
        from control_plane.agent.adaptive.store import MemoryToolStore

        class Boom(CrmSearch):
            async def run(self, args, config=None):
                raise RuntimeError("upstream down")

        store = MemoryToolStore(clock)
        traced, _ = self.make(store, ids, tool=Boom())
        with pytest.raises(RuntimeError):
            await traced.run({"legal_name": "Acme"}, None)
        result = next(
            e.body for e in await store.read_log(SCOPE) if e.type == ToolResult.TYPE
        )
        assert result.ok is False and result.error_kind == "raised"

    async def test_without_capture_nothing_but_hashes_and_short_summaries_are_kept(
        self, clock, ids
    ):
        from control_plane.agent.adaptive.store import MemoryToolStore

        store = MemoryToolStore(clock)
        traced, _ = self.make(store, ids, capture=False)
        await traced.run({"legal_name": "Acme"}, None)
        log = await store.read_log(SCOPE)
        body = next(e.body for e in log if e.type == ToolCall.TYPE)
        result = next(e.body for e in log if e.type == ToolResult.TYPE)
        assert body.args is None and result.output == ""
