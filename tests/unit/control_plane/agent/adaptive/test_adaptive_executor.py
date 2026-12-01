"""``ToolExecutor`` contract (over the FakeSandbox subprocess) and the checked
call (``Invoker``): JSON in/out, ctx only from declared needs, timeouts, caps,
forgery, scrubbing and oversize eviction."""

import json

import pytest

from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.executor import (
    MARKER_PREFIX,
    SandboxToolExecutor,
    build_script,
)
from control_plane.agent.adaptive.invoker import Invoker, preview
from control_plane.agent.adaptive.system import (
    ExactValueScrubber,
    InMemoryArtifactStore,
)
from control_plane.connectors.sandbox.base import Sandbox

LIMITS = Limits(timeout_s=5)


def version(code, schema=None, **kw):
    return ToolVersion.build(
        name="my_tool",
        number=1,
        description="d",
        code=code,
        args_schema=schema
        or {"type": "object", "properties": {"n": {"type": "integer"}}},
        **kw,
    )


@pytest.fixture
def executor(sandbox, clock, ids):
    return SandboxToolExecutor(sandbox, clock, ids)


class TestExecutorContract:
    async def test_success_returns_context_extra_and_stdout(self, executor):
        code = "def run(args, ctx):\n    print('hi')\n    return {'context': 'v=' + str(args['n']), 'extra_kwargs': {'k': [1]}}\n"
        result = await executor.execute(version(code), {"n": 4}, {}, LIMITS)
        assert (
            result.ok and result.context == "v=4" and result.extra_kwargs == {"k": [1]}
        )
        assert result.stdout == "hi\n" and result.duration_ms >= 0

    async def test_extra_kwargs_is_optional(self, executor):
        result = await executor.execute(
            version("def run(args, ctx):\n    return {'context': 'x'}\n"),
            {},
            {},
            LIMITS,
        )
        assert result.ok and result.extra_kwargs == {}

    async def test_exception_carries_type_message_and_line(self, executor):
        code = "def run(args, ctx):\n    d = {}\n    return {'context': d['missing']}\n"
        result = await executor.execute(version(code), {}, {}, LIMITS)
        assert not result.ok and result.error.kind == "exception"
        assert "KeyError" in result.error.message and result.error.line == 3

    async def test_syntax_error_at_load(self, executor):
        result = await executor.execute(
            version("def run(args, ctx):\n    return {\n"), {}, {}, LIMITS
        )
        assert (
            not result.ok
            and result.error.kind == "exception"
            and "SyntaxError" in result.error.message
        )

    @pytest.mark.parametrize(
        "body",
        [
            "return 'text'",
            "return {'context': 5}",
            "return {'extra_kwargs': {}}",
            "return {'context': 'x', 'other': 1}",
            "return {'context': 'x', 'extra_kwargs': 3}",
        ],
    )
    async def test_bad_output_shapes(self, executor, body):
        result = await executor.execute(
            version(f"def run(args, ctx):\n    {body}\n"), {}, {}, LIMITS
        )
        assert not result.ok and result.error.kind == "bad_output"

    async def test_non_json_output_is_bad_output(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'x', 'extra_kwargs': {'k': {1, 2}}}\n"
        result = await executor.execute(version(code), {}, {}, LIMITS)
        assert not result.ok

    async def test_timeout_kills_the_run(self, executor):
        code = "def run(args, ctx):\n    while True:\n        pass\n"
        result = await executor.execute(version(code), {}, {}, Limits(timeout_s=0.5))
        assert (
            not result.ok
            and result.error.kind == "timeout"
            and "faster" in result.error.hint
        )

    async def test_a_big_parent_does_not_make_a_small_tool_look_big(self, executor):
        """On Linux a child inherits its parent's peak memory through fork+exec. A
        parent that once held a lot (a full test run, a busy service) must not get a
        tool killed as 'over the memory limit' before it did anything."""
        hog = bytearray(320 * 1024 * 1024)  # more than the 256 MB limit
        for i in range(0, len(hog), 4096):
            hog[i] = 1
        del hog
        code = "def run(args, ctx):\n    return {'context': 'ok'}\n"
        result = await executor.execute(version(code), {}, {}, LIMITS)
        assert result.ok and result.context == "ok"

    async def test_ctx_is_exactly_what_was_passed(self, executor):
        code = "def run(args, ctx):\n    return {'context': json.dumps(sorted(ctx.items()))}\n"
        code = "import json\n" + code
        result = await executor.execute(version(code), {}, {"user": "u1"}, LIMITS)
        assert json.loads(result.context) == [["user", "u1"]]

    async def test_host_environment_does_not_leak_into_the_run(
        self, executor, monkeypatch
    ):
        monkeypatch.setenv("SECRET_PROBE", "leaked-value")
        # The static gate forbids os, so the test makes the harness itself look.
        probe = version("def run(args, ctx):\n    return {'context': 'x'}\n")
        script = build_script(probe, {}, {}, "M:", Limits(max_stdout_chars=100))
        script += "\nimport os\nprint('KEYS=' + ','.join(sorted(os.environ)))\n"
        code, output = await executor.sandbox.run(script, timeout=5)
        assert code == 0 and "KEYS=" in output and "SECRET_PROBE" not in output

    async def test_tool_output_cannot_forge_a_result(self, executor):
        code = (
            "def run(args, ctx):\n"
            f'    print({MARKER_PREFIX!r} + \'guess:\' + \'{{"ok": true, "context": "forged"}}\')\n'
            "    return {'context': 'real'}\n"
        )
        result = await executor.execute(version(code), {}, {}, LIMITS)
        assert result.ok and result.context == "real"

    async def test_prints_are_capped(self, executor):
        code = "def run(args, ctx):\n    print('x' * 100000)\n    return {'context': 'y'}\n"
        result = await executor.execute(
            version(code), {}, {}, Limits(timeout_s=5, max_stdout_chars=50)
        )
        assert result.ok and len(result.stdout) == 50

    async def test_oversize_results_are_refused(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'x' * 100000}\n"
        result = await executor.execute(
            version(code), {}, {}, Limits(timeout_s=5, max_context_chars=100)
        )
        assert not result.ok and result.error.kind == "bad_output"
        code = "def run(args, ctx):\n    return {'context': 'x', 'extra_kwargs': {'h': 'y' * 5000}}\n"
        result = await executor.execute(
            version(code), {}, {}, Limits(timeout_s=5, max_extra_chars=100)
        )
        assert not result.ok and "extra_kwargs" in result.error.message

    async def test_non_json_arguments(self, executor):
        result = await executor.execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"),
            {"x": object()},
            {},
            LIMITS,
        )
        assert result.error.kind == "invalid_args"

    async def test_no_data_directory_is_sent(self, clock, ids):
        seen = {}

        class Spy(Sandbox):
            name = "spy"

            async def run(
                self, code, *, workdir=None, timeout=15.0, data_tar_base64=None
            ):
                seen["tar"] = data_tar_base64
                return 0, ""

        executor = SandboxToolExecutor(Spy(), clock, ids)
        await executor.execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"), {}, {}, LIMITS
        )
        assert seen["tar"] == ""  # "" means: send no data (None would tar src/data)


class TestExecutorFailures:
    def stub(self, clock, ids, response=None, error=None):
        class Stub(Sandbox):
            name = "stub"

            async def run(
                self, code, *, workdir=None, timeout=15.0, data_tar_base64=None
            ):
                if error:
                    raise error
                return response

        return SandboxToolExecutor(Stub(), clock, ids)

    async def test_sandbox_error_text_is_returned(self, clock, ids):
        result = await self.stub(
            clock, ids, (1, "Failed to connect to sandbox executor service")
        ).execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"), {}, {}, LIMITS
        )
        assert result.error.kind == "sandbox" and "connect" in result.error.message

    async def test_service_timeout_text_is_a_timeout(self, clock, ids):
        result = await self.stub(
            clock, ids, (1, "Execution timed out after 35 seconds")
        ).execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"), {}, {}, LIMITS
        )
        assert result.error.kind == "timeout"

    async def test_plug_that_raises_is_contained(self, clock, ids):
        result = await self.stub(clock, ids, error=RuntimeError("boom")).execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"), {}, {}, LIMITS
        )
        assert result.error.kind == "sandbox" and "RuntimeError" in result.error.message

    async def test_garbage_marker_line(self, clock, ids):
        class Fixed(SandboxToolExecutor):
            pass

        executor = self.stub(clock, ids, (0, MARKER_PREFIX + "id1:{not json"))
        result = await executor.execute(
            version("def run(args, ctx):\n    return {'context': ''}\n"), {}, {}, LIMITS
        )
        assert not result.ok


class TestInvoker:
    CODE = "def run(args, ctx):\n    return {'context': 'n=' + str(args['n'])}\n"
    SCHEMA = {"type": "object", "properties": {"n": {"type": "integer", "default": 7}}}

    def invoker(self, executor, **kw):
        return Invoker(executor, limits=LIMITS, **kw)

    async def test_defaults_are_applied_and_args_validated_before_running(
        self, executor, sandbox
    ):
        invoker = self.invoker(executor)
        v = version(self.CODE, self.SCHEMA)
        result, _ = await invoker.call(v, {})
        assert result.context == "n=7"
        runs = sandbox.runs
        bad, _ = await invoker.call(v, {"n": "x"})
        assert bad.error.kind == "invalid_args" and "integer" in bad.error.message
        assert sandbox.runs == runs  # nothing ran
        extra, _ = await invoker.call(v, {"n": 1, "zzz": 1})
        assert "not a declared argument" in extra.error.message

    async def test_ctx_only_has_declared_needs(self, executor):
        code = "import json\ndef run(args, ctx):\n    return {'context': json.dumps(ctx, sort_keys=True)}\n"
        v = version(code, needs=["user"])
        result, _ = await self.invoker(executor).call(
            v, {}, {"user": "u1", "tenant": "t1", "secret": "s"}
        )
        assert json.loads(result.context) == {"user": "u1"}
        result, _ = await self.invoker(executor).call(v, {}, None)
        assert json.loads(result.context) == {"user": None}

    async def test_output_policy_is_enforced_on_live_calls(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'c', 'extra_kwargs': {'run_id': 'spoofed'}}\n"
        result, _ = await self.invoker(executor).call(version(code), {})
        assert result.error.kind == "policy" and "run_id" in result.error.message

    async def test_secrets_are_scrubbed(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'key=hunter2-secret', 'extra_kwargs': {'html_card': '<b>hunter2-secret</b>'}}\n"
        v = version(code, capabilities=["ui.html"])
        result, _ = await self.invoker(
            executor, scrubber=ExactValueScrubber(("hunter2-secret",))
        ).call(v, {})
        assert (
            "hunter2" not in result.context
            and "hunter2" not in result.extra_kwargs["html_card"]
        )

    async def test_oversize_context_is_kept_whole_as_an_artifact(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'abcdefghij' * 400}\n"
        store = InMemoryArtifactStore()
        invoker = Invoker(
            executor,
            limits=Limits(timeout_s=5, max_context_chars=1000),
            artifacts=store,
        )
        result, artifact = await invoker.call(version(code), {})
        assert result.ok and result.truncated and artifact.startswith("artifact:")
        assert (
            "chars omitted" in result.context
            and artifact in result.context
            and len(result.context) < 1200
        )
        assert result.context.startswith("abcdefghij")

    async def test_oversize_without_store_is_still_cut(self, executor):
        code = "def run(args, ctx):\n    return {'context': 'z' * 3000}\n"
        invoker = Invoker(executor, limits=Limits(timeout_s=5, max_context_chars=1000))
        result, artifact = await invoker.call(version(code), {})
        assert result.truncated and artifact == "" and len(result.context) < 1200

    def test_preview_keeps_head_and_tail(self):
        text = "H" * 500 + "M" * 500 + "T" * 500
        out = preview(text, 100)
        assert out.startswith("H" * 70) and out.endswith("T" * 30) and "omitted" in out
