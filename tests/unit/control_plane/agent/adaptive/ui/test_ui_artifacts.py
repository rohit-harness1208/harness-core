"""Artifacts: the book (mutate in place, minimal patches, at most two live), the
pipeline (static, render, commit), the quality judgement, the screener and the
one door (a tool's ``ui_artifact`` output)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.ui_artifact import (
    ArtifactBook,
    ArtifactError,
    apply_patches,
)
from control_plane.agent.adaptive.ui.pipeline import UiPipeline
from control_plane.agent.adaptive.ui.quality import (
    ProbeInput,
    QualityGate,
    RenderReport,
    ScreenerVerdict,
    judge_report,
)
from control_plane.agent.adaptive.ui.screener import parse_verdict, vision_screener

DESIGN = DesignSystem(
    (("text", "#111"), ("surface", "#fff"), ("accent", "#24d"), ("space-2", "8px")),
    ("Card", "Stat", "Stack"),
)
CARD = (
    "import { Card, Stat } from '@design-system';\n"
    "export default function C() {\n"
    '  return <Card title="Dose"><Stat label="Total" value={42} /></Card>;\n'
    "}\n"
)
GOOD_REPORT = RenderReport(True, text_chars=40, words=6)


class FakeProbe:
    def __init__(self, report: RenderReport = GOOD_REPORT) -> None:
        self.report = report
        self.calls: list[ProbeInput] = []

    async def __call__(self, probe: ProbeInput) -> RenderReport:
        self.calls.append(probe)
        return self.report


def pipeline(probe=None, screener=None, **kw) -> UiPipeline:
    quality = QualityGate(probe, screener, widths=(360,)) if probe else None
    return UiPipeline(design=DESIGN, book=ArtifactBook(**kw), quality=quality)


class TestBook:
    def test_first_version_then_in_place_update(self):
        book = ArtifactBook()
        first = book.commit(
            book.resolve({"artifact_id": "dose", "kind": "react", "source": CARD})
        )
        assert (first.version, first.mutates) == (1, None)
        draft = book.resolve({"artifact_id": "dose", "source": CARD + "// v2"})
        second = book.commit(draft)
        assert (second.version, second.mutates) == (2, "dose")
        assert [a.artifact_id for a in book.live] == ["dose"]
        assert [a.version for a in book.history("dose")] == [1, 2]
        assert second.to_event()["mutates"] == "dose"
        assert "mutates" not in first.to_event()

    def test_patches_are_a_minimal_edit_of_the_live_source(self):
        book = ArtifactBook()
        book.commit(
            book.resolve({"artifact_id": "dose", "kind": "react", "source": CARD})
        )
        draft = book.resolve(
            {
                "artifact_id": "dose",
                "patches": [{"find": "value={42}", "replace": "value={43}"}],
            }
        )
        assert "value={43}" in draft.source and draft.kind == "react"
        assert draft.source.replace("43", "42") == CARD

    @pytest.mark.parametrize(
        "patches,needle",
        [
            ([{"find": "nope", "replace": "x"}], "0 times"),
            ([{"find": "e", "replace": "x"}], "times"),
            ([], "between 1 and"),
            ([{"find": "", "replace": "x"}], "must be"),
            ("x", "list"),
        ],
    )
    def test_bad_patches_teach(self, patches, needle):
        with pytest.raises(ArtifactError) as error:
            apply_patches(CARD, patches)
        assert needle in error.value.message

    def test_mutates_replaces_another_card_and_inherits_its_version(self):
        book = ArtifactBook()
        book.commit(
            book.resolve({"artifact_id": "old", "kind": "html", "source": "<p>a</p>"})
        )
        draft = book.resolve(
            {"artifact_id": "new", "mutates": "old", "kind": "react", "source": CARD}
        )
        artifact = book.commit(draft)
        assert (artifact.version, artifact.mutates) == (2, "old")
        assert [a.artifact_id for a in book.live] == ["new"]

    def test_at_most_two_live_cards_and_the_error_says_how_to_evolve(self):
        book = ArtifactBook()
        for name in ("a", "b"):
            book.commit(
                book.resolve(
                    {"artifact_id": name, "kind": "html", "source": f"<p>{name}</p>"}
                )
            )
        with pytest.raises(ArtifactError) as error:
            book.resolve({"artifact_id": "c", "kind": "html", "source": "<p>c</p>"})
        assert "at most 2" in error.value.message and "mutates" in error.value.hint
        book.close("a")
        book.resolve({"artifact_id": "c", "kind": "html", "source": "<p>c</p>"})

    @pytest.mark.parametrize(
        "raw",
        [
            {"artifact_id": "Bad Id", "kind": "html", "source": "x"},
            {"artifact_id": "a", "kind": "pdf", "source": "x"},
            {"artifact_id": "a", "kind": "html"},
            {"artifact_id": "a", "kind": "html", "source": "x", "patches": []},
            {"artifact_id": "a", "patches": [{"find": "x", "replace": "y"}]},
            {"artifact_id": "a", "kind": "html", "source": "x", "mutates": "ghost"},
            {"artifact_id": "a", "kind": "html", "source": "  "},
        ],
    )
    def test_malformed_requests_are_refused(self, raw):
        with pytest.raises(ArtifactError):
            ArtifactBook().resolve(raw)


class TestPipeline:
    async def test_good_react_card_is_committed_with_tokens_and_version(self):
        probe = FakeProbe()
        pipe = pipeline(probe)
        out = await pipe.process(
            {"artifact_id": "dose", "kind": "react", "source": CARD}
        )
        assert out.ok and out.artifact.version == 1
        assert (
            probe.calls[0].kind == "react" and probe.calls[0].tokens["accent"] == "#24d"
        )
        patched = await pipe.process(
            {"artifact_id": "dose", "patches": [{"find": "42", "replace": "43"}]}
        )
        assert patched.ok and patched.artifact.version == 2
        assert patched.artifact.mutates == "dose" and "43" in patched.artifact.source

    async def test_static_failure_never_reaches_the_browser_and_changes_nothing(self):
        probe = FakeProbe()
        pipe = pipeline(probe)
        out = await pipe.process(
            {
                "artifact_id": "x",
                "kind": "react",
                "source": "export default () => { fetch('/a'); return <div/>; };",
            }
        )
        assert not out.ok and probe.calls == [] and pipe.book.live == ()
        assert any(v.rule == "react_forbidden" for v in out.violations)

    async def test_render_failure_returns_reasons_and_changes_nothing(self):
        bad = RenderReport(True, text_chars=2, overflow_x=True)
        pipe = pipeline(FakeProbe(bad))
        out = await pipe.process({"artifact_id": "x", "kind": "react", "source": CARD})
        assert {v.rule for v in out.violations} == {"render_blank", "render_overflow"}
        assert pipe.book.live == ()
        assert "->" in out.message()

    async def test_a_refused_update_leaves_the_live_version_serving(self):
        pipe = pipeline(FakeProbe())
        await pipe.process({"artifact_id": "x", "kind": "react", "source": CARD})
        out = await pipe.process(
            {
                "artifact_id": "x",
                "kind": "react",
                "source": "export default () => <div>;",
            }
        )
        assert not out.ok
        assert pipe.book.get("x").version == 1

    async def test_kind_must_be_declared_by_a_capability(self):
        out = await pipeline().process(
            {"artifact_id": "x", "kind": "react", "source": CARD}, kinds=("html",)
        )
        assert out.violations[0].rule == "artifact_kind"

    async def test_html_artifacts_use_the_card_policy(self):
        pipe = pipeline(FakeProbe())
        ok = await pipe.process(
            {
                "artifact_id": "h",
                "kind": "html",
                "source": '<p style="color: var(--text)">hi</p>',
            }
        )
        assert ok.ok and ok.artifact.tokens_used == ("text",)
        bad = await pipe.process(
            {"artifact_id": "h2", "kind": "html", "source": "<script>1</script>"}
        )
        assert not bad.ok

    async def test_preview_does_not_commit(self):
        pipe = pipeline(FakeProbe())
        out = await pipe.process(
            {"artifact_id": "x", "kind": "react", "source": CARD}, commit=False
        )
        assert out.ok and pipe.book.live == ()

    async def test_unknown_fields_are_refused(self):
        out = await pipeline().process(
            {"artifact_id": "x", "kind": "html", "source": "<p>a</p>", "foo": 1}
        )
        assert out.violations[0].rule == "artifact_request"


class TestQuality:
    @pytest.mark.parametrize(
        "report,rule",
        [
            (RenderReport(False, errors=("boom",)), "render_failed"),
            (dataclasses.replace(GOOD_REPORT, errors=("x",)), "render_errors"),
            (
                dataclasses.replace(GOOD_REPORT, external_requests=("https://a",)),
                "render_external",
            ),
            (dataclasses.replace(GOOD_REPORT, text_chars=0), "render_blank"),
            (dataclasses.replace(GOOD_REPORT, overflow_x=True), "render_overflow"),
            (dataclasses.replace(GOOD_REPORT, words=999), "render_dense"),
            (dataclasses.replace(GOOD_REPORT, literal_colors=2), "render_literal"),
            (
                dataclasses.replace(GOOD_REPORT, low_contrast=('"a" 1.1:1',)),
                "render_contrast",
            ),
            (dataclasses.replace(GOOD_REPORT, layout_shift=0.5), "render_shift"),
        ],
    )
    def test_each_finding_is_a_rule_with_a_fix(self, report, rule):
        found = judge_report(report, 360)
        assert [v.rule for v in found] == [rule] and found[0].hint

    async def test_no_probe_warns_or_fails_closed(self):
        assert (await QualityGate().check("html", "<p>x</p>")).warnings
        strict = await QualityGate(require_probe=True).check("html", "<p>x</p>")
        assert strict.violations[0].rule == "render_unavailable"

    async def test_probe_crash_fails_closed(self):
        async def boom(_):
            raise RuntimeError("no chromium")

        result = await QualityGate(boom).check("html", "<p>x</p>")
        assert result.violations[0].rule == "render_unavailable"

    async def test_every_width_is_probed(self):
        probe = FakeProbe()
        await QualityGate(probe, widths=(360, 480)).check("html", "<p>x</p>")
        assert [c.width for c in probe.calls] == [360, 480]

    async def test_screener_rejection_blocks_and_outage_only_warns(self):
        shot = dataclasses.replace(GOOD_REPORT, screenshot=b"png")

        async def reject(item):
            return ScreenerVerdict(False, ("text is tiny",))

        async def down(item):
            raise TimeoutError

        blocked = await QualityGate(FakeProbe(shot), reject).check("html", "<p>x</p>")
        assert (
            blocked.violations[0].rule == "screener"
            and "tiny" in blocked.violations[0].message
        )
        degraded = await QualityGate(FakeProbe(shot), down).check("html", "<p>x</p>")
        assert degraded.ok and "unavailable" in degraded.warnings[0]


class TestScreenerAdapter:
    def test_parse_verdicts(self):
        assert parse_verdict('x {"pass": true, "reasons": []} y').passed
        verdict = parse_verdict('{"pass": false, "reasons": ["clipped title"]}')
        assert not verdict.passed and verdict.reasons == ("clipped title",)
        # a rejection that names no defect does not block
        assert parse_verdict('{"pass": false, "reasons": []}').passed
        with pytest.raises(ValueError):
            parse_verdict("looks fine")

    async def test_vision_screener_sends_the_screenshot(self):
        seen = []

        async def judge(instructions, png):
            seen.append((instructions, png))
            return '{"pass": true, "reasons": []}'

        verdict = await vision_screener(judge)(
            SimpleNamespace(screenshot=b"PNG")  # type: ignore[arg-type]
        )
        assert verdict.passed and seen[0][1] == b"PNG" and "JSON" in seen[0][0]


# ---------- the one door (a tool's output), through the real services ----------

CARD_TOOL = (
    "def run(args, ctx):\n"
    "    source = " + repr(CARD) + ".replace('42', str(args['total']))\n"
    "    return {'context': 'shown', 'extra_kwargs': {'ui_artifact': {'kind': 'react', 'source': source}}}\n"
)
CARD_TOOL_SPEC = {
    "op": "create",
    "name": "dose_card",
    "description": "Show the dose card.",
    "args_schema": {
        "type": "object",
        "properties": {"total": {"type": "integer"}},
        "required": ["total"],
    },
    "code": CARD_TOOL,
    "capabilities": ["ui.react"],
    "tests": [
        {"name": "renders", "args": {"total": 7}, "expect": {"contains": "shown"}}
    ],
}


def make_belt(services, context, probe):
    services.quality = QualityGate(probe, widths=(360,))
    return services.toolbelt(context, (), DESIGN)


class TestDoor:
    async def test_tool_output_artifact_is_gated_versioned_and_evolves(
        self, services, context
    ):
        belt = make_belt(services, context, FakeProbe())
        forge = belt.forge_tool.forge
        created = await forge.handle(CARD_TOOL_SPEC)
        assert created["ok"], created
        # the declared test judged the artifact but committed nothing
        assert services.book_for(context).live == ()
        snapshot = await belt.snapshot()
        tool = next(t for t in snapshot.tools if t.name == "dose_card")
        first = await tool.run({"total": 10})
        assert first["extra_kwargs"]["ui_artifact"]["artifact_id"] == "dose_card"
        assert first["extra_kwargs"]["ui_artifact"]["version"] == 1
        # calling again, with new data, mutates the same card in place
        second = await tool.run({"total": 11})
        event = second["extra_kwargs"]["ui_artifact"]
        assert (event["version"], event["mutates"]) == (2, "dose_card")
        assert "value={11}" in event["source"]
        assert [a.artifact_id for a in services.book_for(context).live] == ["dose_card"]

    async def test_tool_without_the_capability_cannot_ship_an_artifact(
        self, services, context
    ):
        belt = make_belt(services, context, FakeProbe())
        spec = dict(CARD_TOOL_SPEC, capabilities=["ui.html"])
        created = await belt.forge_tool.forge.handle(spec)
        assert not created["ok"]
        assert "artifact_kind" in str(created) or "ui.react" in str(created)

    async def test_a_tool_whose_card_fails_the_render_gate_is_not_activated(
        self, services, context
    ):
        bad = dataclasses.replace(GOOD_REPORT, overflow_x=True)
        belt = make_belt(services, context, FakeProbe(bad))
        created = await belt.forge_tool.forge.handle(CARD_TOOL_SPEC)
        assert not created["ok"] and "render_overflow" in str(created)

    async def test_books_are_per_conversation(self, services):
        a = SimpleNamespace(tenant_id="t", user_id="u", thread_id="1")
        b = SimpleNamespace(tenant_id="t", user_id="u", thread_id="2")
        assert services.book_for(a) is services.book_for(a)
        assert services.book_for(a) is not services.book_for(b)
