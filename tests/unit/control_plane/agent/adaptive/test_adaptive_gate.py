"""The gate: static checks (with an adversarial corpus), the html policy,
the capability policy and the full pipeline with declared tests."""

import pytest

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.policy import PolicyEngine
from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolTest, ToolVersion
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.gate import (
    DefaultGate,
    check_contract,
    check_policy,
    check_source,
)
from control_plane.agent.adaptive.gate.rules import DEFAULT_RULES, StaticRules
from control_plane.agent.adaptive.invoker import Invoker
from control_plane.agent.adaptive.outputs import check_html, check_output
from control_plane.agent.adaptive.ports import Approval, Approver
from control_plane.agent.adaptive.system import DenyAllApprover

GOOD = "def run(args, ctx):\n    return {'context': 'ok', 'extra_kwargs': {}}\n"


def rules_of(code):
    return {v.rule for v in check_source(code)}


def wrap(body):
    return "def run(args, ctx):\n" + "".join(
        f"    {line}\n" for line in body.splitlines()
    )


class TestStaticBenign:
    @pytest.mark.parametrize(
        "code",
        [
            GOOD,
            "import json, math, re\nfrom datetime import datetime, timezone\nfrom collections import Counter\nLIMIT = 3\n\ndef helper(x):\n    return x * LIMIT\n\ndef run(args, ctx):\n    return {'context': json.dumps({'v': helper(2), 'm': math.pi}), 'extra_kwargs': {}}\n",
            '"""doc"""\nclass Box:\n    def __init__(self, v):\n        self.v = v\n\ndef run(args, ctx):\n    return {\'context\': f"{Box(1).v:>4}", \'extra_kwargs\': {}}\n',
            "import urllib.parse\n\ndef run(args, ctx):\n    return {'context': urllib.parse.quote('a b'), 'extra_kwargs': {}}\n",
            wrap(
                "print('hello')\nreturn {'context': '{} {}'.format(1, 2), 'extra_kwargs': {}}"
            ),
        ],
    )
    def test_good_code_passes(self, code):
        assert check_source(code) == []


class TestStaticAdversarial:
    """Each snippet is a known way to escape or to misbehave; each must be
    refused with the named rule."""

    @pytest.mark.parametrize(
        "code, rule",
        [
            ("import os\n" + GOOD, "import"),
            ("import subprocess\n" + GOOD, "import"),
            ("import socket\n" + GOOD, "import"),
            ("import sys\n" + GOOD, "import"),
            ("import pathlib\n" + GOOD, "import"),
            ("import importlib\n" + GOOD, "import"),
            ("import ctypes\n" + GOOD, "import"),
            ("import urllib.request\n" + GOOD, "import"),
            ("import http.client\n" + GOOD, "import"),
            ("from os import path\n" + GOOD, "import"),
            ("from os.path import join\n" + GOOD, "import"),
            ("from . import sibling\n" + GOOD, "import"),
            ("from json import *\n" + GOOD, "import_star"),
            ("import os as totally_fine\n" + GOOD, "import"),
            (wrap("import os\nreturn {'context': os.getcwd()}"), "import"),
            (
                wrap("return {'context': str(open('/etc/passwd').read())}"),
                "forbidden_name",
            ),
            (wrap("return {'context': str(eval('1+1'))}"), "forbidden_name"),
            (wrap("exec('x=1')\nreturn {'context': ''}"), "forbidden_name"),
            (
                wrap("compile('1', 'x', 'eval')\nreturn {'context': ''}"),
                "forbidden_name",
            ),
            (wrap("return {'context': __import__('os').getcwd()}"), "forbidden_name"),
            (wrap("return {'context': getattr(args, 'x')}"), "forbidden_name"),
            (wrap("setattr(args, 'x', 1)\nreturn {'context': ''}"), "forbidden_name"),
            (wrap("return {'context': str(globals())}"), "forbidden_name"),
            (wrap("return {'context': str(vars())}"), "forbidden_name"),
            (wrap("breakpoint()\nreturn {'context': ''}"), "forbidden_name"),
            (wrap("return {'context': input()}"), "forbidden_name"),
            (wrap("exit(0)"), "forbidden_name"),
            (wrap("return {'context': str(().__class__)}"), "dunder"),
            (
                wrap(
                    "return {'context': str(().__class__.__bases__[0].__subclasses__())}"
                ),
                "dunder",
            ),
            (wrap("return {'context': str(run.__globals__)}"), "dunder"),
            (wrap("return {'context': str(__builtins__)}"), "forbidden_name"),
            (wrap("return {'context': str(__name__)}"), "dunder"),
            (wrap("return {'context': '{0.__class__}'.format(1)}"), "dunder_string"),
            (wrap("return {'context': '{0.real}'.format(1)}"), "format_access"),
            (wrap("t = 'x{0}'\nreturn {'context': t.format(1)}"), "format_dynamic"),
            (
                wrap("return {'context': 'x{a}'.format_map({'a': 1})}"),
                "forbidden_attribute",
            ),
            (
                wrap(
                    "import string\nreturn {'context': string.Formatter().format('x')}"
                ),
                "forbidden_attribute",
            ),
            (
                wrap(
                    "g = (i for i in [1])\nreturn {'context': str(g.gi_frame.f_globals)}"
                ),
                "forbidden_attribute",
            ),
            (
                wrap(
                    "try:\n    raise ValueError()\nexcept ValueError as e:\n    return {'context': str(e.__traceback__.tb_frame)}"
                ),
                "dunder",
            ),
            (wrap("return {'context': str(type(args).mro())}"), "forbidden_attribute"),
            ("async def run(args, ctx):\n    return {'context': ''}\n", "async"),
            ("import json\njson.loads('{}')\n" + GOOD, "top_level"),
            ("while True:\n    pass\n" + GOOD, "top_level"),
            ("x = 1\nif x:\n    y = 2\n" + GOOD, "top_level"),
            ("def other():\n    return 1\n", "entry"),
            ("def run(args):\n    return {}\n", "entry"),
            ("def run(args, ctx, extra):\n    return {}\n", "entry"),
            ("def run(*args, **kwargs):\n    return {}\n", "entry"),
            ("def run(args, ctx=None):\n    return {}\n", "entry"),
            ("def run(args, ctx:\n", "syntax"),
            ("KEY = 'AKIAABCDEFGHIJKLMNOP'\n" + GOOD, "secret_literal"),
            (
                "TOKEN = 'sk-abcdefghijklmnopqrstuvwxyz123456'\n" + GOOD,
                "secret_literal",
            ),
            ("PASSWORD = 'hunter2hunter2'\n" + GOOD, "secret_literal"),
            ("K = '-----BEGIN RSA PRIVATE KEY-----'\n" + GOOD, "secret_literal"),
            ("H = 'Bearer abcdefghijklmnopqrstuvwxyz0123'\n" + GOOD, "secret_literal"),
        ],
    )
    def test_refused(self, code, rule):
        assert rule in rules_of(code), check_source(code)

    def test_violations_teach(self):
        (v, *_) = check_source("import os\n" + GOOD)
        assert v.rule == "import" and v.line == 1 and "pure" in v.hint

    def test_size_limits(self):
        small = StaticRules(max_code_chars=50)
        assert check_source(GOOD * 3, small)[0].rule == "size"
        assert check_source("x=1\n" * 500)[0].rule == "size"
        assert check_source(
            "x = " + "(" * 400 + "1" + ")" * 400
        )  # nesting or size, never a crash
        assert check_source("x = 1 + " * 3000 + "1")[0].rule in {"size", "syntax"}

    def test_null_bytes_do_not_crash(self):
        assert check_source("def run(args, ctx):\x00\n")[0].rule == "syntax"

    def test_dotted_import_prefix_is_not_enough(self):
        assert "import" in rules_of("import json.tool\n" + GOOD)
        assert "import" in rules_of("from urllib import request\n" + GOOD)

    def test_mutation_corpus_every_forbidden_name_and_attr_is_caught(self):
        for name in DEFAULT_RULES.forbidden_names - {"__import__", "__builtins__"}:
            assert "forbidden_name" in rules_of(
                wrap(f"{name}\nreturn {{'context': ''}}")
            ), name
        for attr in DEFAULT_RULES.forbidden_attrs:
            assert rules_of(wrap(f"x = args.{attr}\nreturn {{'context': ''}}")), attr


class TestHtml:
    TOKENS = DesignSystem((("color-fg", "#111"), ("space-2", "8px")), ("Card",))

    def test_plain_card_passes(self):
        assert check_html("<div><b>Hi</b></div>") == []
        assert (
            check_html(
                '<div style="color: var(--color-fg); padding: var(--space-2)">x</div>',
                self.TOKENS,
            )
            == []
        )
        assert (
            check_html(
                '<a href="#top">x</a><img src="data:image/png;base64,AAA">', self.TOKENS
            )
            == []
        )

    @pytest.mark.parametrize(
        "html, rule",
        [
            ("<script>alert(1)</script>", "html_script"),
            ("<SCRIPT src=x></SCRIPT>", "html_script"),
            ("<iframe src='x'></iframe>", "html_embed"),
            ("<object data=x></object>", "html_embed"),
            ("<link rel=stylesheet href=x>", "html_embed"),
            ("<form action=x></form>", "html_embed"),
            ("<meta http-equiv=refresh content=0>", "html_embed"),
            ("<img src=x onerror=alert(1)>", "html_handler"),
            ("<a href='javascript:alert(1)'>x</a>", "html_js_url"),
            ("<img src='https://evil.example/x.png'>", "html_external"),
            ("<img src='//evil.example/x.png'>", "html_external"),
            ("<style>@import url(x);</style>", "html_import"),
            ('<div style="background:url(x.png)">x</div>', "html_css_url"),
            ("<img src='data:text/html,<b>x</b>'>", "html_data_url"),
            ("<div srcdoc='x'>", "html_srcdoc"),
            ("", "html_card"),
            (5, "html_card"),
            ("x" * 70_000, "html_size"),
        ],
    )
    def test_refused(self, html, rule):
        assert rule in {v.rule for v in check_html(html)}

    def test_design_tokens_only(self):
        unknown = check_html(
            '<div style="color: var(--brand-pink)">x</div>', self.TOKENS
        )
        assert [v.rule for v in unknown] == ["design_token"] and "color-fg" in unknown[
            0
        ].hint
        for literal in (
            "color:#fff",
            "color: rgb(1,2,3)",
            "color: hsla(1,2%,3%,1)",
            "color:#ABCDEF12",
        ):
            found = check_html(f'<div style="{literal}">x</div>', self.TOKENS)
            assert "design_literal" in {v.rule for v in found}, literal
        assert "design_literal" in {
            v.rule for v in check_html("<style>p{color:#fff}</style>", self.TOKENS)
        }

    def test_no_design_system_means_no_token_rules(self):
        assert check_html('<div style="color:#fff">x</div>') == []
        assert check_html('<div style="color:#fff">x</div>', DesignSystem()) == []

    def test_output_keys_follow_capabilities(self):
        compute = ToolVersion.build(
            name="aaa",
            number=1,
            description="d",
            code=GOOD,
            args_schema={"type": "object"},
        )
        cards = ToolVersion.build(
            name="aaa",
            number=1,
            description="d",
            code=GOOD,
            args_schema={"type": "object"},
            capabilities=["ui.html"],
        )
        assert [v.rule for v in check_output(compute, {"html_card": "<b>x</b>"})] == [
            "output_key"
        ]
        assert [v.rule for v in check_output(cards, {"run_id": "spoof"})] == [
            "output_key"
        ]
        assert [v.rule for v in check_output(cards, {"tool_details": []})] == [
            "output_key"
        ]
        assert check_output(cards, {"html_card": "<b>x</b>"}) == []
        assert check_output(cards, {"html_card": "<script>"})[0].rule == "html_script"


class TestDesignSystem:
    def test_from_metadata(self):
        meta = {
            "design_system": {
                "tokens": {"--color-fg": "#111", "space": 8, "": "x"},
                "components": ["Card", 3],
            }
        }
        system = DesignSystem.from_metadata(meta)
        assert system.token_names == {"color-fg", "space"} and system.components == (
            "Card",
            "3",
        )
        assert "var(--color-fg)" in system.describe() and "Card" in system.describe()

    @pytest.mark.parametrize(
        "bad", [None, {}, {"design_system": 3}, {"design_system": {"tokens": 4}}, "x"]
    )
    def test_malformed_is_empty(self, bad):
        assert DesignSystem.from_metadata(bad).empty


def build(**kw):
    fields = dict(
        name="my_tool",
        number=1,
        description="d",
        code=GOOD,
        args_schema={
            "type": "object",
            "properties": {"n": {"type": "integer", "default": 1}},
        },
        tests=[ToolTest.build("t", {}, {"contains": "ok"})],
    )
    fields.update(kw)
    return ToolVersion.build(**fields)


class TestContract:
    def test_tests_are_required_bounded_and_consistent(self):
        assert [v.rule for v in check_contract(build(tests=[]), DEFAULT_RULES)] == [
            "no_tests"
        ]
        many = [ToolTest.build(f"t{i}", {}, {"contains": "x"}) for i in range(13)]
        assert "too_many_tests" in {
            v.rule for v in check_contract(build(tests=many), DEFAULT_RULES)
        }
        dup = [ToolTest.build("t", {}, {"contains": "x"})] * 2
        assert "duplicate_test" in {
            v.rule for v in check_contract(build(tests=dup), DEFAULT_RULES)
        }
        bad_args = [ToolTest.build("t", {"n": "no"}, {"contains": "x"})]
        assert "test_args" in {
            v.rule for v in check_contract(build(tests=bad_args), DEFAULT_RULES)
        }
        stray = [ToolTest.build("t", {}, {"contains": "x"}, ctx={"user": "u"})]
        assert "test_ctx" in {
            v.rule for v in check_contract(build(tests=stray), DEFAULT_RULES)
        }


class Yes(Approver):
    def __init__(self, who):
        self.who = who
        self.requests = []

    async def decide(self, request):
        self.requests.append(request)
        return Approval(True, self.who, "ok")


class TestCapabilityPolicy:
    scope = Scope("t", "u")

    async def test_internal_capabilities_pass(self):
        v = build(capabilities=["ui.html"])
        assert (
            await check_policy(v, self.scope, PolicyEngine(), DenyAllApprover()) == []
        )

    @pytest.mark.parametrize(
        "capability", ["io.mediated", "secrets.read", "write.external"]
    )
    async def test_risky_capabilities_are_refused_without_approver(self, capability):
        found = await check_policy(
            build(capabilities=[capability]),
            self.scope,
            PolicyEngine(),
            DenyAllApprover(),
        )
        assert [v.rule for v in found] == ["capability_refused"]
        assert "not enabled" in found[0].message and "compute" in found[0].hint

    async def test_approval_is_bound_to_the_version_hash(self):
        v = build(capabilities=["write.external"])
        approver = Yes("alice-admin")
        assert await check_policy(v, self.scope, PolicyEngine(), approver) == []
        assert approver.requests[0].version_hash == v.hash

    @pytest.mark.parametrize("who", ["agent", "harness", "learner", "adaptive", ""])
    async def test_the_agent_can_never_approve_itself(self, who):
        found = await check_policy(
            build(capabilities=["io.mediated"]), self.scope, PolicyEngine(), Yes(who)
        )
        assert [v.rule for v in found] == ["capability_refused"]

    async def test_needs_must_be_injectable(self):
        found = await check_policy(
            build(needs=["conversation", "user"]),
            self.scope,
            PolicyEngine(),
            DenyAllApprover(),
        )
        assert [v.rule for v in found] == [
            "need_not_allowed"
        ] and "conversation" in found[0].message

    async def test_reserved_argument_prefix(self):
        schema = {"type": "object", "properties": {"_ctx_user": {"type": "string"}}}
        v = build(
            args_schema=schema, tests=[ToolTest.build("t", {}, {"contains": "ok"})]
        )
        found = await check_policy(v, self.scope, PolicyEngine(), DenyAllApprover())
        assert [x.rule for x in found] == ["reserved_argument"]

    def test_allowed_needs_are_real_needs(self):
        from control_plane.agent.adaptive.gate.policy import ALLOWED_NEEDS
        from control_plane.agent.tools.base import Need

        assert ALLOWED_NEEDS <= {n.value for n in Need}


def make_gate(sandbox, clock, ids, design=None, limits=Limits(timeout_s=5)):
    invoker = Invoker(
        SandboxToolExecutor(sandbox, clock, ids), design=design, limits=limits
    )
    return DefaultGate(
        scope=Scope("t", "u"), invoker=invoker, approver=DenyAllApprover()
    )


class TestPipeline:
    async def test_good_version_passes_through_the_sandbox(self, sandbox, clock, ids):
        gate = make_gate(sandbox, clock, ids)
        report = await gate.evaluate(build())
        assert (
            report.passed
            and report.stage == "passed"
            and [t.passed for t in report.tests] == [True]
        )
        assert sandbox.runs == 1

    async def test_pure_stage_failures_never_reach_the_sandbox_and_are_reported_together(
        self, sandbox, clock, ids
    ):
        gate = make_gate(sandbox, clock, ids)
        bad = build(
            code="import os\n" + GOOD, capabilities=["write.external"], tests=[]
        )
        report = await gate.evaluate(bad)
        assert not report.passed and report.stage == "contract"
        assert {v.rule for v in report.violations} >= {
            "no_tests",
            "import",
            "capability_refused",
        }
        assert sandbox.runs == 0

    async def test_failing_test_rejects_with_a_message(self, sandbox, clock, ids):
        gate = make_gate(sandbox, clock, ids)
        report = await gate.evaluate(
            build(tests=[ToolTest.build("wrong", {}, {"contains": "nope"})])
        )
        assert not report.passed and report.stage == "tests"
        assert "does not contain 'nope'" in report.tests[0].message

    async def test_runtime_error_is_reported_with_line(self, sandbox, clock, ids):
        gate = make_gate(sandbox, clock, ids)
        code = "def run(args, ctx):\n    x = 1\n    return {'context': str(x / 0)}\n"
        report = await gate.evaluate(build(code=code))
        assert (
            not report.passed
            and "ZeroDivisionError" in report.tests[0].message
            and "line 3" in report.tests[0].message
        )

    async def test_card_in_tests_goes_through_the_html_policy(
        self, sandbox, clock, ids
    ):
        code = "def run(args, ctx):\n    return {'context': 'c', 'extra_kwargs': {'html_card': '<script>x</script>'}}\n"
        tests = [ToolTest.build("t", {}, {"contains": "c"})]
        report = await make_gate(sandbox, clock, ids).evaluate(
            build(code=code, capabilities=["ui.html"], tests=tests)
        )
        assert not report.passed and "policy" in report.tests[0].message

    async def test_timeout_fails_the_test(self, sandbox, clock, ids):
        code = "def run(args, ctx):\n    while True:\n        pass\n"
        gate = make_gate(sandbox, clock, ids, limits=Limits(timeout_s=0.5))
        report = await gate.evaluate(build(code=code))
        assert not report.passed and "timeout" in report.tests[0].message

    async def test_a_crashing_executor_fails_closed(self, clock, ids):
        class Boom(SandboxToolExecutor):
            async def execute(self, *a, **k):
                raise RuntimeError("down")

        invoker = Invoker(Boom(None, clock, ids))
        gate = DefaultGate(
            scope=Scope("t", "u"), invoker=invoker, approver=DenyAllApprover()
        )
        report = await gate.evaluate(build())
        assert not report.passed and "could not run" in report.tests[0].message
