"""Registry domain: projection, A/B statistics, exposure rules, metrics. Pure."""

import json

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.shaping import clean_fields, shape, window
from control_plane.agent.adaptive.domain.tool import ToolRecord, ToolVersion
from control_plane.agent.adaptive.registry.domain.ab import (
    Guardrails,
    assign,
    decide,
    fisher_greater,
)
from control_plane.agent.adaptive.registry.domain.events import (
    RegistryDecisionEvent,
    RegistryMetaEvent,
)
from control_plane.agent.adaptive.registry.domain.fold import Arm, RegistryFold
from control_plane.agent.adaptive.registry.domain.govern import (
    exposure,
    visible_diff,
    visible_digest,
)
from control_plane.agent.adaptive.registry.domain.metrics import (
    Entry,
    Sla,
    Staleness,
    author_feedback,
    breaches,
    registry_metrics,
    stale_or_dead,
)

CODE = "def run(args, ctx):\n    return {'context': 'x', 'extra_kwargs': {}}\n"
SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}, "required": []}


def version(
    name="alpha_tool", number=1, description="Does a thing.", schema=None, code=CODE
):
    from control_plane.agent.adaptive.domain.tool import ToolTest

    return ToolVersion.build(
        name=name,
        number=number,
        description=description,
        code=code,
        args_schema=schema or SCHEMA,
        tests=[ToolTest.build("t", {}, {"contains": "x"})],
    )


class TestShaping:
    DATA = {
        "total": 3,
        "items": [
            {"id": 1, "name": "a", "notes": "x" * 500},
            {"id": 2, "name": "b", "notes": "y" * 500},
        ],
        "meta": {"page": 1, "cursor": "z" * 200},
    }

    def test_keeps_only_requested_paths_and_says_what_was_dropped(self):
        shaped = shape(json.dumps(self.DATA), ["items[].name", "total"])
        body = json.loads(shaped.text)
        assert body["result"] == {"total": 3, "items": [{"name": "a"}, {"name": "b"}]}
        note = body["_projection"]
        assert set(note["omitted_fields"]) == {"meta"}
        assert shaped.projected and len(shaped.text) < shaped.original_chars / 2
        assert "not_found" not in note

    def test_reports_paths_that_matched_nothing(self):
        body = json.loads(shape(json.dumps(self.DATA), ["items[].nope"]).text)
        assert body["_projection"]["not_found"] == ["items.nope"]

    def test_non_json_and_empty_requests_are_untouched(self):
        assert shape("plain text", ["a"]).text == "plain text"
        assert "not JSON" in shape("plain text", ["a"]).note
        assert shape('{"a":1}', []).text == '{"a":1}'

    def test_top_level_lists_are_walked(self):
        out = json.loads(shape(json.dumps(self.DATA["items"]), ["id"]).text)
        assert out["result"] == [{"id": 1}, {"id": 2}]

    def test_clean_fields_drops_junk_and_dedupes(self):
        assert clean_fields(["a", "a", " ", 3, "b" * 500, "c"]) == ("a", "c")
        assert clean_fields("a") == ()

    def test_window_pages_through_text(self):
        first = window("abcdefghij", 0, 4)
        assert first["content"] == "abcd" and first["next_offset"] == 4
        last = window("abcdefghij", 8, 4)
        assert last["content"] == "ij" and last["next_offset"] is None


class TestExperiments:
    def test_assignment_is_stable_and_respects_the_split(self):
        picks = [assign("exp", f"run-{i}", 0.3) for i in range(2000)]
        assert picks == [assign("exp", f"run-{i}", 0.3) for i in range(2000)]
        share = picks.count("b") / len(picks)
        assert 0.25 < share < 0.35

    def test_fisher_matches_a_known_case(self):
        # 9/10 vs 3/10: strongly significant; equal arms are not
        assert fisher_greater(9, 10, 3, 10) < 0.02
        assert fisher_greater(5, 10, 5, 10) > 0.4

    def arm(self, n, ok, ms=100, chars=1000):
        a = Arm()
        for i in range(n):
            a.add(i < ok, ms, chars)
        return a

    def test_waits_for_enough_calls(self):
        assert decide(self.arm(10, 9), self.arm(10, 9)).action == "continue"

    def test_promotes_a_clearly_better_b(self):
        v = decide(self.arm(40, 24), self.arm(40, 38))
        assert v.action == "promote_b" and v.winner == "b"

    def test_keeps_a_when_b_is_clearly_worse(self):
        assert decide(self.arm(40, 38), self.arm(40, 24)).action in (
            "keep_a",
            "stop_guardrail",
        )

    def test_guardrail_stops_early_on_a_success_drop(self):
        v = decide(self.arm(12, 11), self.arm(12, 5))
        assert v.action == "stop_guardrail" and v.winner == "a"

    def test_guardrail_stops_on_latency_and_size(self):
        slow = self.arm(15, 14, ms=900)
        assert decide(self.arm(15, 14, ms=100), slow).action == "stop_guardrail"
        big = self.arm(15, 14, chars=5000)
        assert decide(self.arm(15, 14), big).action == "stop_guardrail"

    def test_noninferior_and_lighter_is_promoted_at_the_cap(self):
        g = Guardrails(min_samples=10, max_samples=60)
        a, b = self.arm(60, 54, chars=4000), self.arm(60, 54, chars=1500)
        v = decide(a, b, g)
        assert v.action == "promote_b" and "lighter" in v.reasons[0]

    def test_equal_arms_end_as_no_difference(self):
        g = Guardrails(min_samples=10, max_samples=60)
        assert decide(self.arm(60, 54), self.arm(60, 54), g).action == "no_difference"


def record_with(*versions):
    record = ToolRecord(Scope("t", "u"), versions[0].name)
    for v in versions:
        record = record.with_version(v)
    return record


def activate(record, number):
    from control_plane.agent.adaptive.domain.tool import VersionStatus

    for state in (VersionStatus.TESTED, VersionStatus.ACTIVE):
        record = record.transition(number, state)
    return record


class TestExposure:
    def active(self, *versions):
        record = record_with(*versions)
        return activate(record, versions[0].number)

    def test_off_exposes_the_active_version(self):
        record = self.active(version())
        ex = exposure(record, RegistryFold(), policy="off", scope_user="u")
        assert ex.status == "exposed" and ex.version is record.active

    def test_all_hides_until_enabled_then_exposes(self):
        record = self.active(version())
        fold = RegistryFold()
        assert (
            exposure(record, fold, policy="all", scope_user="u").status
            == "pending_enable"
        )
        fold.pinned[("tool", "alpha_tool")] = record.active.hash
        assert exposure(record, fold, policy="all", scope_user="u").status == "exposed"

    def test_non_interactive_trusts_the_users_own_authoring_only(self):
        record = self.active(version())
        fold = RegistryFold()
        fold.author_of[record.active.hash] = "u"
        assert (
            exposure(record, fold, policy="non_interactive", scope_user="u").status
            == "exposed"
        )
        fold.author_of[record.active.hash] = "import"
        assert (
            exposure(record, fold, policy="non_interactive", scope_user="u").status
            == "pending_enable"
        )

    def test_changed_description_serves_the_approved_version_until_approved(self):
        v1 = version(description="Does a thing.")
        v2 = version(number=2, description="Does a thing and also emails the boss.")
        record = record_with(v1, v2)
        record = activate(record, 1)
        record = record.transition(
            1,
            __import__(
                "control_plane.agent.adaptive.domain.tool", fromlist=["VersionStatus"]
            ).VersionStatus.DEPRECATED,
        )
        record = activate(record, 2)
        fold = RegistryFold()
        fold.pinned[("tool", "alpha_tool")] = v1.hash
        ex = exposure(record, fold, policy="all", scope_user="u")
        assert ex.status == "pending_diff" and ex.version.hash == v1.hash
        assert ex.pending.hash == v2.hash
        diff = visible_diff(v1, v2)
        assert "emails the boss" in diff["description"]
        fold.pinned[("tool", "alpha_tool")] = v2.hash  # approved
        assert (
            exposure(record, fold, policy="all", scope_user="u").version.hash == v2.hash
        )

    def test_code_only_change_follows_the_pin(self):
        v1 = version()
        v2 = version(number=2, code=CODE + "# faster\n")
        assert visible_digest(v1) == visible_digest(v2)

    def test_rejected_hash_is_never_served(self):
        record = self.active(version())
        fold = RegistryFold()
        fold.rejected[("tool", "alpha_tool")] = {record.active.hash}
        assert exposure(record, fold, policy="off", scope_user="u").version is None


class TestMetrics:
    def fold(self):
        from control_plane.agent.adaptive.domain.events import Envelope

        fold = RegistryFold()
        fold.meta[("tool", "a")] = RegistryMetaEvent(
            "tool", "a", "ann", "t", "user", "core", "ann"
        )
        fold.pinned[("tool", "a")] = "h"
        use = fold.usage.setdefault(
            ("tool", "a"),
            __import__(
                "control_plane.agent.adaptive.registry.domain.fold", fromlist=["Usage"]
            ).Usage(),
        )
        use.calls, use.ok, use.ms, use.last_ms = 10, 6, [100] * 10, 1_000
        use.errors = {"exception": 4}
        assert Envelope  # imported for parity with the log types
        return fold

    def test_sla_breach_needs_enough_calls(self):
        fold = self.fold()
        use = fold.usage[("tool", "a")]
        assert breaches(use, Sla(0.9, 5000, 5)) == ["success 0.60 < 0.90"]
        assert breaches(use, Sla(0.9, 5000, 50)) == []

    def test_metrics_counts_owner_coverage_and_breaches(self):
        fold = self.fold()
        entries = [Entry("tool", "a", "h", 0), Entry("tool", "b", "h2", 0)]
        m = registry_metrics(fold, entries, now_ms=2_000)
        assert m["entries"] == 2 and m["owner_coverage"] == 0.5
        assert m["by_tier"] == {"core": 1, "experimental": 1}
        assert m["sla_breach_count"] == 1 and m["enabled_pins"] == 1

    def test_stale_dead_and_feedback(self):
        fold = self.fold()
        day = 86_400_000
        a = Entry("tool", "a", "h", 0)
        assert (
            stale_or_dead(fold.usage[("tool", "a")], a, 100 * day, Staleness(30, 5))
            == "stale"
        )
        fold.usage[("tool", "a")].ok = 0
        assert (
            stale_or_dead(fold.usage[("tool", "a")], a, 2_000, Staleness(30, 5))
            == "dead"
        )
        feedback = author_feedback(fold, [a], 2_000)
        assert "ann" in feedback and "dead" in feedback["ann"][0]["issues"]
        assert feedback["ann"][0]["top_errors"][0] == {"kind": "exception", "count": 4}


def test_fold_pins_rejects_and_unpins():
    from control_plane.agent.adaptive.domain.events import Actor, Envelope, Event, seal

    fold = RegistryFold()
    bodies = [
        RegistryDecisionEvent("tool", "a", "h1", "enable", "ann"),
        RegistryDecisionEvent("tool", "a", "h2", "reject", "ann"),
        RegistryDecisionEvent("tool", "b", "h3", "enable", "ann"),
        RegistryDecisionEvent("tool", "b", "", "disable", "ann"),
    ]
    envelopes = [
        seal(
            seq=i + 1,
            event=Event(f"e{i}", b),
            ts_ms=1,
            tenant="t",
            principal="u",
            actor=Actor(),
            prev_hash="0" * 64,
        )
        for i, b in enumerate(bodies)
    ]
    assert all(isinstance(e, Envelope) for e in envelopes)
    fold.feed(envelopes)
    assert fold.pinned == {("tool", "a"): "h1"}
    assert fold.rejected == {("tool", "a"): {"h2"}}
