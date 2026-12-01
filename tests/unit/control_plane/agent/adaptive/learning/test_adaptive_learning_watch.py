"""Watchdogs: deterministic detection, baselines from observed behavior,
persistence, model-classified meaning with a floor, repair through the gate,
and injected-fault drills (detection, time to detect, false positives)."""

import json

import pytest
from adaptive_learning_support import SCOPE, context, make_services

from control_plane.agent.adaptive.domain.events import (
    Actor,
    Event,
    ToolCall,
    ToolResult,
)
from control_plane.agent.adaptive.learning.domain.watch import (
    DetectConfig,
    Observation,
    SignalPlan,
    build_baseline,
    detect,
    is_empty,
    max_severity,
    shape_of,
)
from control_plane.agent.adaptive.learning.testing import ScriptedLearner
from control_plane.agent.adaptive.learning.watch.drills import (
    Fault,
    FaultInjectingExecutor,
    run_drill,
)
from control_plane.agent.adaptive.learning.watch.engine import ToolWatch

SUMMARY = {
    "op": "create",
    "name": "deal_summary",
    "description": "Total value, count and currency of a list of deals.",
    "args_schema": {
        "type": "object",
        "properties": {
            "deals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"amount": {"type": "number"}},
                },
            }
        },
        "required": ["deals"],
    },
    "code": (
        "import json\n\n"
        "def run(args, ctx):\n"
        "    deals = args['deals']\n"
        "    total = sum(d['amount'] for d in deals)\n"
        "    return {'context': json.dumps({'total': total, 'count': len(deals), 'currency': 'USD'}), 'extra_kwargs': {}}\n"
    ),
    "tests": [
        {
            "name": "two",
            "args": {"deals": [{"amount": 5}, {"amount": 7}]},
            "expect": {"contains": '"total": 12'},
        },
        {
            "name": "one",
            "args": {"deals": [{"amount": 3}]},
            "expect": {"contains": '"count": 1'},
        },
        {"name": "none", "args": {"deals": []}, "expect": {"contains": '"total": 0'}},
    ],
}
TEXT_TOOL = {
    "op": "create",
    "name": "shout",
    "description": "Upper-case the text.",
    "args_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    "code": "def run(args, ctx):\n    return {'context': args['text'].upper(), 'extra_kwargs': {}}\n",
    "tests": [{"name": "up", "args": {"text": "hi"}, "expect": {"context": "HI"}}],
}


PLAN = {
    "signals": list(SignalPlan().signals),
    "critical_fields": [],
    "empty_is_normal": False,
    "latency_factor": 4.0,
    "note": "",
}


def obs(
    ok=True,
    ms=20,
    shape=None,
    empty=False,
    version="v1",
    error="",
    tool="t",
    source="probe",
):
    shape = (
        {"$": "object", "$.total": "number", "$.count": "number"}
        if shape is None
        else shape
    )
    return Observation(
        tool, version, 0, ok, ms, error, shape if ok else None, empty, source=source
    )


class TestDetectionIsDeterministic:
    base = build_baseline([obs() for _ in range(6)])

    def kinds(self, window, plan=SignalPlan(), **kw):
        return {s.kind for s in detect(self.base, plan, window, **kw)}

    def test_a_healthy_window_raises_nothing(self):
        assert self.kinds([obs() for _ in range(8)]) == set()

    def test_the_baseline_is_learned_from_behavior(self):
        assert self.base.required == ("$", "$.count", "$.total")
        assert self.base.failure_rate == 0 and self.base.latency_median == 20

    def test_failures_slowness_empties_renames_and_churn(self):
        assert "failure_rate" in self.kinds(
            [obs(ok=False, error="exception")] * 3 + [obs()]
        )
        assert "latency" in self.kinds([obs(ms=5000) for _ in range(4)])
        assert "empty_results" in self.kinds([obs(empty=True) for _ in range(4)])
        renamed = {"$": "object", "$.sum": "number", "$.count": "number"}
        found = detect(self.base, SignalPlan(), [obs(shape=renamed) for _ in range(4)])
        drift = next(s for s in found if s.kind == "shape_drift")
        assert drift.floor == "breaking" and drift.data["missing"] == ["$.total"]
        assert "version_churn" in self.kinds(
            [obs()] * 3, versions_seen={"a", "b", "c", "d"}
        )

    def test_a_retyped_field_and_a_new_field(self):
        retyped = {"$": "object", "$.total": "string", "$.count": "number"}
        s = detect(self.base, SignalPlan(), [obs(shape=retyped)] * 4)[0]
        assert s.data["retyped"] == ["$.total"]
        added = {
            "$": "object",
            "$.total": "number",
            "$.count": "number",
            "$.tax": "number",
        }
        s = detect(self.base, SignalPlan(), [obs(shape=added)] * 4)[0]
        assert s.floor == "cosmetic" and s.data["added"] == ["$.tax"]

    def test_one_failure_in_a_window_is_noise(self):
        assert self.kinds([obs(ok=False)] + [obs()] * 7) == set()
        assert self.kinds([obs(ok=False), obs(), obs()]) == set()

    def test_the_plan_decides_which_signals_matter(self):
        window = [obs(empty=True)] * 4
        assert "empty_results" in self.kinds(window)
        live = [obs(empty=True, source="live") for _ in range(4)]
        assert self.kinds(live, SignalPlan(empty_is_normal=True)) == set()
        # known-good probe inputs coming back empty is a change whatever the plan says
        assert "empty_results" in self.kinds(window, SignalPlan(empty_is_normal=True))
        assert self.kinds(window, SignalPlan(signals=("latency",))) == set()
        gone = {"$": "object", "$.count": "number", "$.total": "number"}
        critical = SignalPlan(critical_fields=("$.currency",))
        assert "shape_drift" in self.kinds([obs(shape=gone)] * 4, critical)

    def test_helpers(self):
        assert shape_of('{"a": [{"b": 1}]}') == {
            "$": "object",
            "$.a": "array",
            "$.a[]": "object",
            "$.a[].b": "number",
        }
        assert shape_of("plain text") is None and shape_of("{broken") is None
        assert all(
            is_empty(x) for x in ("", "[]", "{}", '{"a": [], "b": null}', "null")
        )
        assert not is_empty('{"a": 0}') and not is_empty("hello")
        assert max_severity("cosmetic", "scope", "breaking") == "scope"
        assert DetectConfig().failure_margin == 0.4


@pytest.fixture
async def watched(clock, ids, sandbox):
    """Services with learning on, two tools created through the forge, and a
    watch over a fault-injecting executor."""
    script = {
        "watch_plan": {
            "signals": list(SignalPlan().signals),
            "critical_fields": [],
            "empty_is_normal": False,
            "latency_factor": 4.0,
            "note": "",
        },
        "classify": {
            "severity": "cosmetic",
            "action": "escalate",
            "rationale": "a person looks",
        },
    }
    model = ScriptedLearner(script)
    services = make_services(clock, ids, sandbox, model=model)
    belt = services.toolbelt(context())
    for spec in (SUMMARY, TEXT_TOOL):
        out = await belt.forge.handle(spec)
        assert out["ok"], out
    faulty = FaultInjectingExecutor(services.executor)
    watch = ToolWatch(
        store=services.store,
        executor=faulty,
        clock=clock,
        ids=ids,
        config=services.learning.config,
        model=model,
        forge_for=lambda scope: services.toolbelt(context()).forge,
    )
    return services, watch, faulty, model


class TestTheWatchdog:
    async def test_a_healthy_tool_is_baselined_then_quiet(self, watched):
        services, watch, faulty, model = watched
        first = await watch.cycle(SCOPE, "deal_summary")
        assert first.status == "baselined" and model.count("watch_plan") == 1
        noise = [await watch.cycle(SCOPE, "deal_summary") for _ in range(30)]
        assert all(
            r.status == "ok" and not r.signals for r in noise
        )  # 0 false positives
        log = await services.store.read_log(SCOPE)
        assert [e.type for e in log].count("watch_baseline") == 1

    async def test_the_baseline_survives_a_new_watcher(self, watched, clock, ids):
        services, watch, faulty, model = watched
        await watch.cycle(SCOPE, "deal_summary")
        again = ToolWatch(
            store=services.store,
            executor=faulty,
            clock=clock,
            ids=ids,
            config=services.learning.config,
        )
        report = await again.cycle(SCOPE, "deal_summary")
        assert report.status == "ok"  # loaded from the log, not re-learned

    async def test_a_signal_must_persist_before_anything_happens(self, watched):
        services, watch, faulty, model = watched
        await watch.cycle(SCOPE, "deal_summary")
        for _ in range(4):
            await watch.cycle(SCOPE, "deal_summary")
        faulty.fault = Fault("slow", "latency", ms=9000)
        first = await watch.cycle(SCOPE, "deal_summary")
        assert first.status == "ok" and not first.signals  # median not yet moved
        reports = [await watch.cycle(SCOPE, "deal_summary") for _ in range(3)]
        faulty.fault = None
        assert any(r.status == "signalled" for r in reports)
        assert model.count("classify") <= 1

    async def test_the_floor_can_be_raised_but_never_lowered(self, watched, clock, ids):
        services, watch, faulty, model = watched
        for reply, expect in (
            (
                {"severity": "cosmetic", "action": "accept", "rationale": "fine"},
                ("breaking", "fix"),
            ),
            (
                {"severity": "scope", "action": "fix", "rationale": "new power"},
                ("scope", "escalate"),
            ),
        ):
            watch.model = ScriptedLearner({"classify": reply, "watch_plan": PLAN})
            watch.forge_for = None
            watch.reset(SCOPE, "deal_summary")
            await watch.cycle(SCOPE, "deal_summary")
            for _ in range(3):
                await watch.cycle(SCOPE, "deal_summary")
            faulty.fault = Fault("return_empty", "empty_results")
            reports = [await watch.cycle(SCOPE, "deal_summary") for _ in range(4)]
            faulty.fault = None
            signalled = next(r for r in reports if r.status == "signalled")
            assert signalled.severity == expect[0]
            assert signalled.action == "escalate" if expect[1] == "fix" else True
            assert signalled.overrides

    async def test_a_tool_that_broke_is_repaired_through_the_gate_and_verified(
        self, watched
    ):
        services, watch, faulty, model = watched
        await watch.cycle(SCOPE, "deal_summary")
        for _ in range(3):
            await watch.cycle(SCOPE, "deal_summary")
        version = (await services.store.load(SCOPE)).records["deal_summary"].active
        # the world changed: callers now send "value" instead of "amount"
        bad_args = {"deals": [{"value": 4}, {"value": 9}]}
        events = []
        for i in range(6):
            events += [
                Event(
                    f"lc{i}",
                    ToolCall(
                        call_id=f"x{i}",
                        tool="deal_summary",
                        hash=version.hash,
                        args=bad_args,
                    ),
                ),
                Event(
                    f"lr{i}",
                    ToolResult(
                        call_id=f"x{i}",
                        ok=False,
                        summary="KeyError: 'amount'",
                        error_kind="exception",
                    ),
                ),
            ]
        await services.store.append(SCOPE, events, actor=Actor("adaptive", "run-9"))
        fixed_code = (
            "import json\n\n"
            "def run(args, ctx):\n"
            "    deals = args['deals']\n"
            "    total = sum(d.get('amount', d.get('value', 0)) for d in deals)\n"
            "    return {'context': json.dumps({'total': total, 'count': len(deals), 'currency': 'USD'}), 'extra_kwargs': {}}\n"
        )
        tests = [
            {
                "name": "old",
                "args": {"deals": [{"amount": 5}, {"amount": 7}]},
                "expect": {"contains": '"total": 12'},
            },
            {"name": "new", "args": bad_args, "expect": {"contains": '"total": 13'}},
        ]
        schema = json.loads(json.dumps(SUMMARY["args_schema"]))
        schema["properties"]["deals"]["items"]["properties"]["value"] = {
            "type": "number"
        }
        watch.model = ScriptedLearner(
            {
                "classify": {
                    "severity": "breaking",
                    "action": "fix",
                    "rationale": "callers send a renamed field",
                },
                "fix": {
                    "code": fixed_code,
                    "args_schema_json": json.dumps(schema),
                    "tests_json": json.dumps(tests),
                    "reason": "accept value as well as amount",
                },
                "watch_plan": {
                    "signals": ["failure_rate"],
                    "critical_fields": [],
                    "empty_is_normal": False,
                    "latency_factor": 4.0,
                    "note": "",
                },
            }
        )
        reports = [await watch.cycle(SCOPE, "deal_summary") for _ in range(3)]
        done = next(r for r in reports if r.status == "signalled")
        assert done.action == "fix" and done.fixed is True, (
            done.fix_error,
            done.overrides,
        )
        record = (await services.store.load(SCOPE)).records["deal_summary"]
        assert record.active.number == 2 and "value" in record.active.code
        assert [e.status.value for e in record.entries] == ["deprecated", "active"]

    async def test_a_fix_the_gate_refuses_is_escalated_not_applied(self, watched):
        services, watch, faulty, model = watched
        await watch.cycle(SCOPE, "deal_summary")
        faulty.fault = Fault("fail", "failure_rate")
        watch.model = ScriptedLearner(
            {
                "classify": {"severity": "breaking", "action": "fix", "rationale": "x"},
                "fix": {
                    "code": "import os\ndef run(args, ctx):\n    return {'context': 'x'}",
                    "args_schema_json": "",
                    "tests_json": "[]",
                    "reason": "bad",
                },
            }
        )
        reports = [await watch.cycle(SCOPE, "deal_summary") for _ in range(4)]
        done = next(r for r in reports if r.status == "signalled")
        assert done.fixed is False and done.action == "escalate"
        assert (await services.store.load(SCOPE)).records[
            "deal_summary"
        ].active.number == 1
        assert watch.flagged


class TestDrills:
    async def test_every_applicable_fault_is_detected_with_no_false_positives(
        self, watched
    ):
        services, watch, faulty, model = watched
        report = await run_drill(watch, faulty, SCOPE, "deal_summary")
        by = {o.fault: o for o in report.outcomes}
        assert report.detection_rate == 1.0 and report.passed
        assert report.idle_false_positives == 0 and report.idle_cycles >= 20
        for name in ("rename_field", "return_empty", "slow", "fail"):
            assert by[name].detected and 2 <= by[name].cycles_to_detect <= 6
            assert by[name].virtual_seconds == by[name].cycles_to_detect * 300
        assert by["blip"].false_confirmed == 0  # a one-cycle transient is not drift
        log = await services.store.read_log(SCOPE)
        assert [e.type for e in log].count("watch_drill") == 1

    async def test_a_text_tool_cannot_have_a_field_renamed_so_it_is_not_counted(
        self, watched
    ):
        services, watch, faulty, model = watched
        report = await run_drill(
            watch,
            faulty,
            SCOPE,
            "shout",
            faults=[
                Fault("rename_field", "shape_drift"),
                Fault("return_empty", "empty_results"),
            ],
        )
        by = {o.fault: o for o in report.outcomes}
        assert not by["rename_field"].applicable and by["return_empty"].detected
        assert report.detection_rate == 1.0

    async def test_a_tool_that_fails_its_drill_is_flagged(self, watched):
        services, watch, faulty, model = watched
        watch.model = ScriptedLearner(
            {
                "watch_plan": {**PLAN, "signals": ["latency"], "note": "only speed"},
                "classify": {
                    "severity": "cosmetic",
                    "action": "escalate",
                    "rationale": "x",
                },
            }
        )
        report = await run_drill(watch, faulty, SCOPE, "deal_summary")
        assert not report.passed and report.detection_rate < 1.0
        assert (SCOPE.key, "deal_summary") in watch.flagged
        drill = next(
            e for e in await services.store.read_log(SCOPE) if e.type == "watch_drill"
        )
        assert drill.body.flagged is True and drill.body.passed is False
