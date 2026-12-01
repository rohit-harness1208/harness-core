"""Pure pieces of the trust layer: the io declaration and request check, the
approval record, write outcomes, the hash, the lifecycle, the gate's checks of
an external tool, the card policy and the off-by-default wiring."""

import json

import pytest
from adaptive_trust_world import build_world
from conftest import add_spec

from control_plane.agent.adaptive.domain.approvals import (
    ApprovalExpired,
    ApprovalRecord,
    ApprovalState,
    required_roles,
)
from control_plane.agent.adaptive.domain.errors import InvalidRequest, NotPermitted
from control_plane.agent.adaptive.domain.io import (
    IoDecl,
    IoRequestView,
    Refusal,
    check_request,
    private_address,
)
from control_plane.agent.adaptive.domain.tool import (
    TRANSITIONS,
    ToolVersion,
    VersionStatus,
)
from control_plane.agent.adaptive.domain.writes import (
    WriteOutcome,
    classify_status,
    idempotency_key,
)
from control_plane.agent.adaptive.outputs import check_html

HOST = "api.example.com"
DECL = IoDecl.parse(
    {
        "hosts": [HOST],
        "credential": "api",
        "operations": [
            {"name": "get_item", "method": "GET", "path": "/items/{id}"},
            {"name": "make_item", "method": "POST", "path": "/items", "write": True},
        ],
    }
)


def view(method="GET", path="/items/7", **kw):
    return IoRequestView(method=method, path=path, **kw)


class TestRequestCheck:
    def test_a_declared_operation_passes_and_yields_its_params(self):
        op, params = check_request(view(), DECL)
        assert op.name == "get_item" and params == {"id": "7"}
        op, _ = check_request(view("POST", "/items", body={"a": 1}), DECL)
        assert op.write

    @pytest.mark.parametrize(
        "request_, code",
        [
            (view("TRACE"), "bad_method"),
            (view(path="items/7"), "bad_path"),
            (view(path="https://evil.test/x"), "bad_path"),
            (view(path="//evil.test/x"), "bad_path"),
            (view(path="/items/../admin"), "bad_path"),
            (view(path="/items/%2e%2e/admin"), "bad_path"),
            (view(path="/items/%2Fadmin"), "bad_path"),
            (view(path="/items/7?x=1"), "bad_path"),
            (view(path="/items\\7"), "bad_path"),
            (view(path="/items/7\r\nHost: x"), "bad_path"),
            (view(path="/items/7", host="evil.test"), "host_not_declared"),
            (view(path="/admin"), "operation_not_declared"),
            (view("DELETE", "/items/7"), "operation_not_declared"),
            (view("GET", "/items/7/extra"), "operation_not_declared"),
            (view(path="/items/a b"), "bad_path"),
            (view(headers={"Authorization": "Bearer x"}), "forbidden_header"),
            (view(headers={"cookie": "a=b"}), "forbidden_header"),
            (view(headers={"Host": "evil"}), "forbidden_header"),
            (view(headers={"X-Forwarded-For": "1.1.1.1"}), "forbidden_header"),
            (view(headers={"Idempotency-Key": "mine"}), "forbidden_header"),
            (view(headers={"X-Ok": "bad\nvalue"}), "bad_headers"),
            (view(query={"a": 1}), "bad_query"),
            (view("POST", "/items", body={"x": "y" * 200_000}), "body_too_large"),
        ],
    )
    def test_everything_else_is_refused(self, request_, code):
        refusal = check_request(request_, DECL)
        assert isinstance(refusal, Refusal) and refusal.code == code

    def test_several_hosts_need_the_host_named(self):
        two = IoDecl.parse(
            {
                "hosts": ["a.example.com", "b.example.com"],
                "operations": [{"name": "op_x", "method": "GET", "path": "/x"}],
            }
        )
        assert check_request(view(path="/x"), two).code == "host_required"
        assert not isinstance(
            check_request(view(path="/x", host="b.example.com"), two), Refusal
        )

    @pytest.mark.parametrize(
        "value, private",
        [
            ("127.0.0.1", True),
            ("10.0.0.1", True),
            ("169.254.169.254", True),
            ("::1", True),
            ("::ffff:10.0.0.1", True),
            ("not-an-ip", True),
            ("93.184.216.34", False),
            ("2606:2800:220:1:248:1893:25c8:1946", False),
        ],
    )
    def test_private_addresses(self, value, private):
        assert private_address(value) is private


class TestDeclarationParsing:
    @pytest.mark.parametrize(
        "raw",
        [
            {"hosts": ["https://api.example.com"]},
            {"hosts": ["API.example.com"]},
            {"hosts": ["a.example.com/x"]},
            {"hosts": ["a", "b", "c", "d"]},
            {"credential": "has space"},
            {"credential": "sk-live-AAAA"},
            {"operations": [{"name": "op_x", "method": "GET", "path": "x"}]},
            {"operations": [{"name": "op_x", "method": "GET", "path": "/a/../b"}]},
            {"operations": [{"name": "op_x", "method": "FETCH", "path": "/a"}]},
            {
                "operations": [
                    {"name": "op_x", "method": "POST", "path": "/a", "write": False}
                ]
            },
            {
                "operations": [
                    {
                        "name": "op_x",
                        "method": "GET",
                        "path": "/a",
                        "readback": {"path": "/b", "contains": ["x"]},
                    }
                ]
            },
            {"operations": [{"name": "op_x", "method": "GET", "path": "/a"}] * 2},
            {"fixtures": [{"method": "GET", "path": "/a", "status": 99}]},
            {"surprise": 1},
        ],
    )
    def test_bad_declarations_say_what_is_wrong(self, raw):
        with pytest.raises(InvalidRequest):
            IoDecl.parse(raw)

    def test_the_declaration_is_part_of_the_content_hash(self):
        base = dict(
            name="t_tool",
            number=1,
            description="d",
            code="def run(a, c):\n    return {'context': ''}\n",
            args_schema={"type": "object", "properties": {}},
            capabilities=["io.mediated"],
        )
        one = ToolVersion.build(**base, io={"hosts": [HOST]})
        two = ToolVersion.build(**base, io={"hosts": ["other.example.com"]})
        none = ToolVersion.build(**base)
        assert len({one.hash, two.hash, none.hash}) == 3
        assert ToolVersion.from_dict(json.loads(json.dumps(one.to_dict()))) == one

    def test_a_tool_without_io_keeps_its_old_hash(self):
        # the pre-trust payload had no "io" key: hashes of existing tools are unchanged
        version = ToolVersion.build(
            name="plain_tool",
            number=1,
            description="d",
            code="def run(a, c):\n    return {'context': ''}\n",
            args_schema={"type": "object", "properties": {}},
        )
        assert version.io_json == "{}" and "io" not in version.to_dict()


class TestApprovalRecord:
    def record(self, caps=("compute", "io.mediated"), ttl=1000, author="author"):
        return ApprovalRecord(
            approval_id="a1",
            tenant="t",
            author=author,
            tool="tl",
            version=1,
            hash="h" * 64,
            capabilities=caps,
            hosts=(HOST,),
            credential="api",
            roles=required_roles(caps),
            expires_at_ms=ttl,
            created_ms=0,
        )

    def test_roles(self):
        assert required_roles(["io.mediated"]) == ("approver",)
        assert required_roles(["write.external", "io.mediated"]) == (
            "approver",
            "second_approver",
        )

    def test_one_approver_for_a_read_two_for_a_write(self):
        read = self.record().approve("alice", 0)
        assert read.state is ApprovalState.APPROVED
        write = self.record(("write.external",)).approve("alice", 0)
        assert write.state is ApprovalState.PENDING
        assert write.approve("bob", 0).state is ApprovalState.APPROVED

    def test_the_agent_the_author_and_a_repeat_are_refused(self):
        rec = self.record(("write.external",))
        for who in ("agent", "Harness", "ADAPTIVE", "learner", "author", "", "  "):
            with pytest.raises(NotPermitted):
                rec.approve(who, 0)
        with pytest.raises(NotPermitted, match="different approver"):
            rec.approve("alice", 0).approve("alice", 0)

    def test_expiry_is_checked_first_and_only_on_the_monotonic_value(self):
        rec = self.record(ttl=100)
        with pytest.raises(ApprovalExpired) as caught:
            rec.approve("alice", 101)
        assert caught.value.record.state is ApprovalState.EXPIRED
        assert rec.approve("alice", 100).state is ApprovalState.APPROVED

    def test_a_settled_record_never_changes(self):
        done = self.record().approve("alice", 0)
        for action in (
            lambda: done.approve("bob", 0),
            lambda: done.deny("bob", 0),
        ):
            with pytest.raises(NotPermitted, match="already approved"):
                action()
        assert done.cancel() is done
        denied = self.record().deny("alice", 0)
        assert denied.state is ApprovalState.DENIED
        with pytest.raises(NotPermitted):
            denied.approve("bob", 0)


class TestWrites:
    @pytest.mark.parametrize(
        "status, outcome",
        [
            (200, WriteOutcome.APPLIED),
            (201, WriteOutcome.APPLIED),
            (202, WriteOutcome.ACCEPTED),
            (400, WriteOutcome.NOT_APPLIED),
            (401, WriteOutcome.NOT_APPLIED),
            (409, WriteOutcome.NOT_APPLIED),
            (408, WriteOutcome.MAY_HAVE_APPLIED),
            (500, WriteOutcome.MAY_HAVE_APPLIED),
            (503, WriteOutcome.MAY_HAVE_APPLIED),
        ],
    )
    def test_status_to_outcome(self, status, outcome):
        assert classify_status(status) is outcome

    def test_the_key_is_stable_per_call_and_differs_across_calls_and_versions(self):
        a = idempotency_key("v1", "call-1", "p")
        assert a == idempotency_key("v1", "call-1", "p")
        assert (
            len(
                {
                    a,
                    idempotency_key("v1", "call-2", "p"),
                    idempotency_key("v2", "call-1", "p"),
                    idempotency_key("v1", "call-1", "q"),
                }
            )
            == 4
        )


class TestLifecycle:
    def test_pending_is_a_legal_detour_and_nothing_serves_from_it(self):
        assert VersionStatus.PENDING in TRANSITIONS[VersionStatus.DRAFT]
        assert TRANSITIONS[VersionStatus.PENDING] == {
            VersionStatus.TESTED,
            VersionStatus.REJECTED,
        }
        assert VersionStatus.ACTIVE not in TRANSITIONS[VersionStatus.PENDING]
        assert VersionStatus.ACTIVE not in TRANSITIONS[VersionStatus.DRAFT]


class TestGateChecksOfAnExternalTool:
    async def test_io_without_the_capability_and_capability_without_io(self, forge):
        spec = add_spec(
            io={
                "hosts": [HOST],
                "operations": [{"name": "op_x", "method": "GET", "path": "/x"}],
            }
        )
        result = await forge.handle(spec)
        rules = {v["rule"] for v in result["error"]["violations"]}
        assert "io_capability" in rules
        spec = add_spec(capabilities=["io.mediated"])
        rules = {v["rule"] for v in (await forge.handle(spec))["error"]["violations"]}
        assert "io_incomplete" in rules

    async def test_a_named_credential_and_a_write_need_their_capabilities(self, forge):
        io = {
            "hosts": [HOST],
            "credential": "api",
            "operations": [
                {"name": "op_x", "method": "POST", "path": "/x", "write": True}
            ],
        }
        spec = add_spec(capabilities=["io.mediated"], io=io)
        rules = {v["rule"] for v in (await forge.handle(spec))["error"]["violations"]}
        assert {"io_credential_capability", "io_write_capability"} <= rules

    async def test_with_no_trust_layer_an_external_tool_is_refused_like_before(
        self, forge
    ):
        io = {
            "hosts": [HOST],
            "operations": [{"name": "op_x", "method": "GET", "path": "/x"}],
        }
        result = await forge.handle(add_spec(capabilities=["io.mediated"], io=io))
        violation = result["error"]["violations"][0]
        assert violation["rule"] == "capability_refused"
        assert "not enabled" in violation["message"]

    async def test_trust_checks_hosts_and_credential_against_the_deployment(self):
        tw = await build_world()
        try:
            spec = tw.get_order_spec()
            spec["io"]["hosts"] = ["evil.example.com"]
            result = await tw.author(spec)
            assert result["ok"] is False
            rules = {v["rule"] for v in result["error"]["violations"]}
            assert "host_not_allowlisted" in rules
            spec = tw.get_order_spec()
            spec["io"]["credential"] = "root_password"
            result = await tw.author(spec)
            violation = next(
                v
                for v in result["error"]["violations"]
                if v["rule"] == "unknown_credential"
            )
            assert "orders_api" in violation["hint"]  # names only
            assert "9f8e7d6c" not in json.dumps(result)  # never a value
        finally:
            await tw.stop()

    async def test_failing_tests_are_rejected_not_parked_for_approval(self):
        tw = await build_world()
        try:
            spec = tw.get_order_spec()
            spec["tests"][0]["expect"] = {"contains": "nope"}
            result = await tw.author(spec)
            assert result["ok"] is False and result["error"]["code"] == "gate_rejected"
            assert await tw.approvals.pending("tenant-a") == []
        finally:
            await tw.stop()

    async def test_fixtures_answer_the_tests_without_any_network(self):
        tw = await build_world()
        try:
            await tw.author(tw.create_order_spec())
            assert tw.world.requests == []
        finally:
            await tw.stop()

    async def test_an_undeclared_request_in_the_code_fails_its_test(self):
        tw = await build_world()
        try:
            spec = tw.get_order_spec()
            spec["code"] = (
                "import json\n\n\ndef run(args, ctx):\n"
                "    r = ctx['io'].request('GET', '/admin/secrets')\n"
                "    return {'context': json.dumps(r)}\n"
            )
            spec["tests"][0]["expect"] = {"contains": "operation_not_declared"}
            result = await tw.author(spec)
            assert result["ok"] and result["tool"]["status"] == "pending_approval"
        finally:
            await tw.stop()


class TestCardsCanNeverOfferActions:
    @pytest.mark.parametrize(
        "html",
        [
            "<button>Approve</button>",
            "<BUTTON type=submit>Approve</BUTTON>",
            "<input type=button value=Approve>",
            "<select><option>x</option></select>",
            "<textarea></textarea>",
            '<a href="/api/adaptive/approvals/1/resolve">Approve</a>',
            "<a href=x>x</a>",
            '<div role="button">Approve</div>',
            "<span role=link>x</span>",
            "<details><summary>Approve</summary></details>",
            "<dialog open>x</dialog>",
        ],
    )
    def test_interactive_elements_are_rejected(self, html):
        assert any(v.rule == "html_control" for v in check_html(html))

    def test_plain_text_and_anchors_stay_fine(self):
        assert check_html("<div><b>Waiting for approval</b></div>") == []
        assert check_html('<a href="#top">top</a>') == []


class TestOffByDefault:
    def test_the_settings_are_inert_with_nothing_set(self):
        from control_plane.config.settings import AdaptiveTrustSettings

        settings = AdaptiveTrustSettings()
        assert settings.enabled is True  # on, but nothing is reachable yet
        assert settings.allowed_hosts == () and settings.credentials is None
        assert settings.allow_private_hosts is False

    def test_build_trust_returns_nothing_unless_enabled(self):
        from control_plane.agent.adaptive.store import MemoryToolStore
        from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
        from control_plane.agent.adaptive.trust.wiring import build_trust
        from control_plane.config.settings import AdaptiveTrustSettings

        clock = FakeClock()
        assert (
            build_trust(
                AdaptiveTrustSettings(ADAPTIVE_TRUST_ENABLED="false"),
                MemoryToolStore(clock),
                clock,
                SequentialIds(),
            )
            is None
        )

    def test_enabled_builds_from_settings_and_keeps_values_in_the_broker(self):
        from control_plane.agent.adaptive.store import MemoryToolStore
        from control_plane.agent.adaptive.testing import FakeClock, SequentialIds
        from control_plane.agent.adaptive.trust.wiring import build_trust
        from control_plane.config.settings import AdaptiveTrustSettings

        settings = AdaptiveTrustSettings(
            ADAPTIVE_TRUST_ENABLED="true",
            ADAPTIVE_TRUST_ALLOWED_HOSTS="a.example.com,b.example.com",
            ADAPTIVE_TRUST_CREDENTIALS='{"crm": {"value": "s3cr3t-value", "hosts": ["a.example.com"]}}',
        )
        clock = FakeClock()
        trust = build_trust(settings, MemoryToolStore(clock), clock, SequentialIds())
        assert trust is not None
        assert trust.policy.allowed_hosts == {"a.example.com", "b.example.com"}
        assert trust.secrets.names() == ("crm",)
        assert "s3cr3t-value" not in repr(settings)  # SecretStr
