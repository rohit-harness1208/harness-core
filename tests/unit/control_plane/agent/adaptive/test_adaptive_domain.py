"""The pure domain: capabilities, scope, schema, checks, versions and their
hash, the lifecycle table, the event envelope and chain, and the policy."""

import dataclasses
import random

import pytest

from control_plane.agent.adaptive.domain import projection
from control_plane.agent.adaptive.domain.capability import (
    Capability,
    OpClass,
    Risk,
    op_class_of,
    parse_capabilities,
)
from control_plane.agent.adaptive.domain.checks import (
    check_expectation,
    validate_expect,
)
from control_plane.agent.adaptive.domain.errors import (
    AdaptiveError,
    HashMismatch,
    IllegalTransition,
    IntegrityError,
    InvalidName,
    InvalidRequest,
    NoIdentity,
    UnknownCapability,
    VersionNotFound,
)
from control_plane.agent.adaptive.domain.events import (
    GENESIS,
    Actor,
    Event,
    RunStarted,
    ToolVersionEvent,
    body_from_dict,
    seal,
    verify_chain,
)
from control_plane.agent.adaptive.domain.policy import (
    Effect,
    PolicyEngine,
    Rule,
    Subject,
)
from control_plane.agent.adaptive.domain.schema import (
    canonical_json,
    validate_instance,
    validate_schema,
    with_defaults,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import (
    TRANSITIONS,
    ToolRecord,
    ToolState,
    ToolTest,
    ToolVersion,
    VersionStatus,
    validate_name,
)

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def version(number=1, code="def run(args, ctx):\n    return {'context': 'x'}\n", **kw):
    fields = dict(
        name="my_tool",
        number=number,
        description="Does a thing.\nMore.",
        code=code,
        args_schema=SCHEMA,
        tests=[ToolTest.build("t", {"n": 1}, {"contains": "x"})],
    )
    fields.update(kw)
    return ToolVersion.build(**fields)


# ---------- capabilities, scope, names ----------


class TestCapabilityScopeNames:
    def test_compute_is_always_present_and_sorted(self):
        caps = parse_capabilities(["ui.html"])
        assert [c.value for c in caps] == ["compute", "ui.html"]
        assert parse_capabilities([]) == (Capability.COMPUTE,)

    def test_unknown_capability_lists_the_known_ones(self):
        with pytest.raises(UnknownCapability) as error:
            parse_capabilities(["net.egress"])
        assert (
            "compute" in error.value.hint and error.value.code == "unknown_capability"
        )

    def test_risk_and_op_class(self):
        assert Capability.UI_HTML.risk is Risk.INTERNAL
        assert Capability.IO_MEDIATED.risk is Risk.RISKY
        assert op_class_of([Capability.COMPUTE]) is OpClass.READ
        assert op_class_of([Capability.WRITE_EXTERNAL]) is OpClass.WRITE

    def test_scope_keys_and_validation(self):
        user = Scope("t1", "u1")
        assert user.key == "t1/u1" and not user.is_tenant
        assert user.tenant_scope() == Scope("t1") and Scope("t1").is_tenant
        for bad in ("", "a/b", "../x", None, "x" * 200):
            with pytest.raises(NoIdentity):
                Scope(bad, "u")
        with pytest.raises(NoIdentity):
            Scope("t", "bad id")

    def test_names(self):
        assert validate_name("show_card_2") == "show_card_2"
        for bad in ("Ab", "ab", "1abc", "has-dash", "x" * 60, None, 5):
            with pytest.raises(InvalidName):
                validate_name(bad)
        with pytest.raises(InvalidName):
            validate_name("tool", reserved={"tool"})

    def test_errors_are_machine_readable(self):
        error = AdaptiveError("m", hint="h", details={"x": 1})
        assert error.to_dict() == {
            "code": "adaptive_error",
            "message": "m",
            "hint": "h",
            "x": 1,
        }


# ---------- schema and checks ----------


class TestSchema:
    def test_valid_and_invalid_schemas(self):
        assert validate_schema(SCHEMA) == []
        assert validate_schema([]) != []
        assert validate_schema({"type": "array"}) != []  # top level must be object
        assert any(
            "unsupported" in p for p in validate_schema({"type": "object", "$ref": "x"})
        )
        assert any(
            "undeclared" in p
            for p in validate_schema({"type": "object", "required": ["a"]})
        )
        assert (
            validate_schema({"type": "object", "properties": {"a": {"type": "wat"}}})
            != []
        )
        deep = {"type": "object"}
        node = deep
        for _ in range(7):
            node["properties"] = {"c": {"type": "object"}}
            node = node["properties"]["c"]
        assert any("deeper" in p for p in validate_schema(deep))

    def test_instances(self):
        assert validate_instance(SCHEMA, {"n": 3}) == []
        assert any("required" in p for p in validate_instance(SCHEMA, {}))
        assert any("integer" in p for p in validate_instance(SCHEMA, {"n": "3"}))
        assert any("integer" in p for p in validate_instance(SCHEMA, {"n": True}))
        assert any("declared" in p for p in validate_instance(SCHEMA, {"n": 1, "z": 2}))
        loose = {**SCHEMA, "additionalProperties": True}
        assert validate_instance(loose, {"n": 1, "z": 2}) == []

    def test_bounds_enum_items(self):
        schema = {
            "type": "object",
            "properties": {
                "s": {
                    "type": "string",
                    "enum": ["a", "b"],
                    "minLength": 1,
                    "maxLength": 1,
                },
                "x": {"type": "number", "minimum": 0, "maximum": 1},
                "l": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 1,
                    "maxItems": 2,
                },
            },
        }
        assert validate_instance(schema, {"s": "a", "x": 0.5, "l": [1]}) == []
        problems = validate_instance(schema, {"s": "zz", "x": 2, "l": [1, "a", 3]})
        text = " ".join(problems)
        assert (
            "one of" in text
            and "<= 1" in text
            and "at most 2" in text
            and "l[1]" in text
        )
        assert (
            validate_instance(schema, {"x": -1}) != []
            and validate_instance(schema, {"l": []}) != []
        )

    def test_defaults_and_canonical(self):
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer", "default": 5}},
        }
        assert with_defaults(schema, {}) == {"n": 5}
        assert with_defaults(schema, {"n": 1}) == {"n": 1}
        assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'
        with pytest.raises(ValueError):
            canonical_json(float("nan"))


class TestChecks:
    def test_validate_expect(self):
        assert validate_expect({"contains": "x"}) == []
        assert validate_expect({}) != [] and validate_expect({"nope": 1}) != []
        assert (
            validate_expect({"contains": []}) != []
            and validate_expect({"context": 1}) != []
        )
        assert validate_expect({"extra_kwargs": {}}) != []

    def test_check_expectation(self):
        assert check_expectation({"context": "ab"}, "ab", {}) == []
        assert check_expectation({"context": "ab"}, "ac", {})
        assert check_expectation({"contains": ["a", "b"]}, "ab", {}) == []
        assert (
            len(
                check_expectation(
                    {"contains": ["a", "z"], "not_contains": "b"}, "ab", {}
                )
            )
            == 2
        )
        assert check_expectation({"extra_kwargs": {"k": 1}}, "", {"k": 1}) == []
        assert check_expectation({"extra_kwargs": {"k": 1}}, "", {})
        assert check_expectation({"extra_kwargs": {"k": 1}}, "", {"k": 2})


# ---------- versions and the hash ----------


class TestVersion:
    def test_hash_covers_content_not_number_or_time(self):
        a = version(number=1, created_at_ms=1)
        b = version(number=7, created_at_ms=99)
        assert a.hash == b.hash and len(a.hash) == 64
        assert (
            version(code="def run(args, ctx):\n    return {'context': 'y'}\n").hash
            != a.hash
        )
        assert version(description="Other.").hash != a.hash

    def test_hash_covers_every_field(self):
        base = version()
        variants = [
            version(args_schema={**SCHEMA, "additionalProperties": True}),
            version(needs=["user"]),
            version(capabilities=["ui.html"]),
            version(tests=[ToolTest.build("t", {"n": 2}, {"contains": "x"})]),
        ]
        assert len({base.hash, *(v.hash for v in variants)}) == 5

    def test_needs_and_capabilities_are_order_free(self):
        assert version(needs=["b", "a"]).hash == version(needs=["a", "b"]).hash
        assert (
            version(capabilities=["ui.html", "compute"]).hash
            == version(capabilities=["ui.html"]).hash
        )

    def test_tampering_is_refused(self):
        v = version()
        with pytest.raises(HashMismatch):
            dataclasses.replace(v, code="def run(args, ctx):\n    return {}\n")
        data = v.to_dict()
        data["code"] = "evil"
        with pytest.raises(IntegrityError):
            ToolVersion.from_dict(data)
        with pytest.raises(IntegrityError):
            ToolVersion.from_dict({"name": "x"})

    def test_roundtrip(self):
        v = version(needs=["user"], capabilities=["ui.html"])
        assert ToolVersion.from_dict(v.to_dict()) == v
        assert v.summary == "Does a thing." and v.capability_set == {
            Capability.COMPUTE,
            Capability.UI_HTML,
        }

    def test_build_validation(self):
        for kwargs in (
            {"args_schema": {"type": "array"}},
            {"description": " "},
            {"code": ""},
        ):
            with pytest.raises(InvalidRequest):
                version(**kwargs)
        with pytest.raises(UnknownCapability):
            version(capabilities=["root"])

    def test_declared_tests(self):
        t = ToolTest.build("n", {"a": 1}, {"contains": "x"}, ctx={"user": "u"})
        assert (
            t.args == {"a": 1}
            and t.ctx == {"user": "u"}
            and t.expect == {"contains": "x"}
        )
        assert ToolTest.from_raw(t.to_dict()) == t
        for raw in (
            5,
            {"name": "n", "expect": {"contains": "x"}, "extra": 1},
            {"name": "", "args": {}, "expect": {"contains": "x"}},
            {"name": "n", "args": {}, "expect": {}},
        ):
            with pytest.raises(InvalidRequest):
                ToolTest.from_raw(raw)
        with pytest.raises(InvalidRequest):
            ToolTest.build("n", {"a": object()}, {"contains": "x"})


# ---------- lifecycle ----------


class TestLifecycle:
    def record(self):
        return ToolRecord(Scope("t", "u"), "my_tool").with_version(version())

    def test_happy_path_and_pointer(self):
        rec = self.record()
        assert rec.state is ToolState.INACTIVE and rec.active is None
        rec = rec.transition(1, VersionStatus.TESTED).transition(
            1, VersionStatus.ACTIVE
        )
        assert (
            rec.state is ToolState.ACTIVE
            and rec.active.number == 1
            and rec.activations == (1,)
        )

    def test_every_illegal_move_is_refused(self):
        statuses = list(VersionStatus)
        for source in statuses:
            for target in statuses:
                if target in TRANSITIONS[source]:
                    continue
                rec = self.record()
                rec = dataclasses.replace(
                    rec, entries=(dataclasses.replace(rec.entries[0], status=source),)
                )
                with pytest.raises(IllegalTransition):
                    rec.transition(1, target)

    def test_one_active_version_at_most(self):
        rec = self.record().with_version(
            version(2, code="def run(args, ctx):\n    return {'context': 'y'}\n")
        )
        rec = rec.transition(1, VersionStatus.TESTED).transition(
            1, VersionStatus.ACTIVE
        )
        rec = rec.transition(2, VersionStatus.TESTED)
        with pytest.raises(IllegalTransition):
            rec.transition(2, VersionStatus.ACTIVE)

    def test_versions_must_follow_in_order(self):
        with pytest.raises(IllegalTransition):
            self.record().with_version(version(3))
        with pytest.raises(VersionNotFound):
            self.record().entry(9)
        with pytest.raises(VersionNotFound):
            self.record().entry("1")

    def test_random_walks_keep_the_invariants(self):
        rng = random.Random(7)
        for _ in range(60):
            rec = self.record()
            for step in range(40):
                if rng.random() < 0.2:
                    rec = rec.with_version(
                        version(
                            rec.next_number,
                            code=f"def run(args, ctx):\n    return {{'context': '{step}'}}\n",
                        )
                    )
                number = rng.randint(1, len(rec.entries))
                target = rng.choice(list(VersionStatus))
                try:
                    rec = rec.transition(number, target)
                except IllegalTransition:
                    pass
                actives = [e for e in rec.entries if e.status is VersionStatus.ACTIVE]
                assert len(actives) <= 1
            # REJECTED is terminal: nothing ever leaves it
            for entry in rec.entries:
                if entry.status is VersionStatus.REJECTED:
                    assert not TRANSITIONS[entry.status]

    def test_previous_activation(self):
        rec = self.record().with_version(
            version(2, code="def run(args, ctx):\n    return {'context': 'y'}\n")
        )
        rec = rec.transition(1, VersionStatus.TESTED).transition(
            1, VersionStatus.ACTIVE
        )
        assert rec.previous_activation() is None
        rec = (
            rec.transition(1, VersionStatus.DEPRECATED)
            .transition(2, VersionStatus.TESTED)
            .transition(2, VersionStatus.ACTIVE)
        )
        assert rec.previous_activation() == 1


# ---------- events ----------


class TestEvents:
    def envelope(self, seq=1, prev=GENESIS, **kw):
        return seal(
            seq=seq,
            event=Event(kw.get("id", f"e{seq}"), RunStarted("user")),
            ts_ms=10,
            tenant="t",
            principal="u",
            actor=Actor("adaptive", "r1"),
            prev_hash=prev,
        )

    def test_chain_verifies_and_detects_edits(self):
        a = self.envelope(1)
        b = self.envelope(2, a.hash)
        verify_chain([a, b])
        verify_chain([])
        with pytest.raises(IntegrityError):
            verify_chain([b])  # missing first
        with pytest.raises(IntegrityError):
            verify_chain([a, dataclasses.replace(b, body_json='{"trigger":"evil"}')])
        with pytest.raises(IntegrityError):
            verify_chain([a, dataclasses.replace(b, tenant="other")])
        with pytest.raises(IntegrityError):
            verify_chain([dataclasses.replace(a, seq=2)])

    def test_body_roundtrip_and_unknown_type(self):
        env = self.envelope()
        assert env.body == RunStarted("user")
        assert body_from_dict(
            "run_started", {"trigger": "x", "future_field": 1}
        ) == RunStarted("x")
        with pytest.raises(IntegrityError):
            body_from_dict("nope", {})
        with pytest.raises(IntegrityError):
            type(env).from_dict({"seq": 1})

    def test_envelope_carries_host_context(self):
        env = self.envelope()
        assert (env.tenant, env.principal, env.run_id, env.v) == ("t", "u", "r1", 1)

    def test_projection_checks_events_against_content(self):
        scope = Scope("t", "u")
        v = version()
        draft = ToolVersionEvent("my_tool", 1, v.hash, "draft", content=v.to_dict())
        records = {}
        projection.apply(records, scope, draft)
        assert records["my_tool"].entries[0].status is VersionStatus.DRAFT
        with pytest.raises(IntegrityError):
            projection.apply({}, scope, dataclasses.replace(draft, hash="0" * 64))
        with pytest.raises(IntegrityError):
            projection.apply({}, scope, dataclasses.replace(draft, state="active"))
        with pytest.raises(IntegrityError):
            projection.apply(
                records, scope, ToolVersionEvent("my_tool", 1, "bad", "tested")
            )


# ---------- policy ----------


class TestPolicy:
    engine = PolicyEngine()

    def test_phase_one_rules(self):
        assert self.engine.evaluate(Subject("compute")).effect is Effect.ALLOW
        assert self.engine.evaluate(Subject("ui.html")).effect is Effect.ALLOW
        for risky in ("io.mediated", "secrets.read", "write.external"):
            assert self.engine.evaluate(Subject(risky)).effect is Effect.ASK

    def test_unknown_and_unmatched_are_denied(self):
        assert self.engine.evaluate(Subject("teleport")).effect is Effect.DENY
        assert PolicyEngine([]).evaluate(Subject("compute")).effect is Effect.DENY

    def test_floor_keeps_risky_from_plain_allow(self):
        engine = PolicyEngine([Rule(Effect.ALLOW, "oops", "io.mediated")])
        assert engine.evaluate(Subject("io.mediated")).effect is Effect.ASK

    def test_deny_beats_ask_beats_allow(self):
        engine = PolicyEngine(
            [
                Rule(Effect.ALLOW, "a", "compute"),
                Rule(Effect.ASK, "b", "compute", OpClass.READ),
                Rule(Effect.DENY, "c", None, OpClass.READ),
            ]
        )
        assert engine.evaluate(Subject("compute", OpClass.READ)).effect is Effect.DENY
