"""The latency work of the adaptive loop (no network): the catalog prefetch is
shown to the model but never stored, a result-reporting round may go to the
fast model, and the gate runs the declared tests together."""

import asyncio
import json
import time

from conftest import add_spec
from langchain_core.messages import HumanMessage, ToolMessage
from test_adaptive_runtime import make_context, run_turn

from control_plane.agent.adaptive.domain.report import ExecutionResult, Limits
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolTest, ToolVersion
from control_plane.agent.adaptive.gate import DefaultGate
from control_plane.agent.adaptive.invoker import Invoker
from control_plane.agent.adaptive.middleware import PRELOAD_CALL_ID, reports_a_result
from control_plane.agent.adaptive.ports import ToolExecutor
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import ScriptedModel, call, say
from control_plane.sdk.testing import ScriptedAdaptiveRuntime as AdaptiveAgent


def result(name, content, call_id="c1", **kw):
    return ToolMessage(content=content, name=name, tool_call_id=call_id, **kw)


class TestReportsAResult:
    def test_a_created_tools_success_is_reported(self):
        assert reports_a_result([HumanMessage("x"), result("remind", '{"a":1}')])

    def test_the_meta_tool_steers_the_next_step(self):
        assert not reports_a_result([result("tool", '{"ok":true}')])

    def test_a_failure_is_not_reported_by_the_fast_model(self):
        assert not reports_a_result([result("remind", '{"ok":false,"error":{}}')])
        assert not reports_a_result([result("remind", "boom", status="error")])

    def test_a_human_message_last_is_not_a_report(self):
        assert not reports_a_result([result("remind", "{}"), HumanMessage("more")])
        assert not reports_a_result([])

    def test_every_parallel_result_must_be_a_success(self):
        ok, bad = result("a", "{}", "1"), result("b", '{"ok":false}', "2")
        assert not reports_a_result([ok, bad])
        assert reports_a_result([ok, result("b", "{}", "2")])


class TestCatalogPrefetch:
    async def test_the_model_sees_the_catalog_and_the_store_does_not(self, services):
        agent = AdaptiveAgent(services=services)
        seen = []

        def look(messages):
            seen.append(messages)
            return say("hi")

        model = ScriptedModel([look])
        ctx = make_context()
        _, items, new = await run_turn(agent, model, ctx)
        sent = seen[0]
        kinds = [type(m).__name__ for m in sent]
        # system, the turn's human message, then the prefetched list call + result
        assert kinds[:4] == [
            "SystemMessage",
            "HumanMessage",
            "AIMessage",
            "ToolMessage",
        ]
        assert sent[2].tool_calls[0]["id"] == PRELOAD_CALL_ID
        assert json.loads(sent[3].content)["op"] == "list"
        # never stored in the conversation
        stored = json.dumps(items[-1].messages)
        assert PRELOAD_CALL_ID not in stored

    async def test_the_prefetch_does_not_move_within_a_turn(self, services):
        """Later rounds keep the same prefix (the cached part of the prompt)."""
        agent = AdaptiveAgent(services=services)
        model = ScriptedModel(
            [
                call("tool", add_spec(), "c1"),
                call("add_numbers", {"a": 1, "b": 2}, "c2"),
                say("3"),
            ]
        )
        await run_turn(agent, model)
        first, last = model.calls[0], model.calls[-1]
        prefix = len(first)  # system, human, preloaded pair
        assert [m.content for m in last[:prefix]] == [m.content for m in first]

    async def test_a_prefetch_failure_never_fails_the_turn(self, services, monkeypatch):
        from control_plane.agent.adaptive import exposure

        async def broken(self):
            raise RuntimeError("store down")

        monkeypatch.setattr(exposure.Toolbelt, "preload", broken)
        agent = AdaptiveAgent(services=services)
        model = ScriptedModel([say("hi")])
        _, _, new = await run_turn(agent, model)
        assert new and not any(isinstance(m, ToolMessage) for m in model.calls[0])


class TestFastModelRouting:
    async def test_only_the_reporting_round_goes_to_the_fast_model(self, services):
        agent = AdaptiveAgent(services=services)
        fast = ScriptedModel([say("done")])
        fast._n = 100  # message ids must differ from the main model's
        main = ScriptedModel(
            [
                call("tool", add_spec(), "c1"),
                call("add_numbers", {"a": 1, "b": 2}, "c2"),
            ]
        )
        main.fast = fast
        _, _, new = await run_turn(agent, main)
        assert len(main.calls) == 2 and len(fast.calls) == 1
        assert new[-1]["data"]["content"] == "done"

    async def test_no_fast_model_means_the_main_one_answers(self, services):
        agent = AdaptiveAgent(services=services)
        main = ScriptedModel(
            [
                call("tool", add_spec(), "c1"),
                call("add_numbers", {"a": 1, "b": 2}, "c2"),
                say("3"),
            ]
        )
        _, _, new = await run_turn(agent, main)
        assert len(main.calls) == 3

    async def test_a_fast_model_that_cannot_be_built_falls_back(self, services):
        class Broken(ScriptedModel):
            def chat_model(self, prompt=None):
                raise RuntimeError("no deployment")

        agent = AdaptiveAgent(services=services)
        main = ScriptedModel(
            [
                call("tool", add_spec(), "c1"),
                call("add_numbers", {"a": 1, "b": 2}, "c2"),
                say("3"),
            ]
        )
        main.fast = Broken([])
        _, _, new = await run_turn(agent, main)
        assert new[-1]["data"]["content"] == "3"


class SlowExecutor(ToolExecutor):
    def __init__(self, delay):
        self.delay, self.running, self.peak = delay, 0, 0

    async def execute(self, version, args, ctx, limits):
        self.running += 1
        self.peak = max(self.peak, self.running)
        await asyncio.sleep(self.delay)
        self.running -= 1
        return ExecutionResult(ok=True, context="ok", extra_kwargs={})


class TestGateRunsTestsTogether:
    async def test_declared_tests_overlap_and_keep_their_order(self):
        executor = SlowExecutor(0.2)
        gate = DefaultGate(
            scope=Scope("t", "u"),
            invoker=Invoker(executor, limits=Limits()),
            approver=DenyAllApprover(),
        )
        spec = add_spec()
        tests = tuple(
            ToolTest.build(f"t{i}", {"a": i, "b": 1}, {"contains": "ok"})
            for i in range(4)
        )
        version = ToolVersion.build(
            name="add_numbers",
            number=1,
            description="Add.",
            args_schema=spec["args_schema"],
            code=spec["code"],
            tests=tests,
        )
        started = time.perf_counter()
        report = await gate.evaluate(version)
        took = time.perf_counter() - started
        assert report.passed
        assert [t.name for t in report.tests] == ["t0", "t1", "t2", "t3"]
        assert executor.peak == 4 and took < 0.6  # not 4 x 0.2 s
