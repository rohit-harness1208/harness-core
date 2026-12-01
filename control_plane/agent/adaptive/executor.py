"""``ToolExecutor`` over the existing ``connectors.sandbox.Sandbox`` socket.

The sandbox takes a script and answers ``(exit code, output)``. This adapter
wraps a tool version in a small harness script: JSON in (base64, so tool code
can not break out of a literal), the tool's ``run(args, ctx)`` executed with
its prints captured and capped, and one marked result line out. The marker
carries a per-run nonce, so what the tool prints can not forge a result.

I/O contract (see DESIGN.md): ``run(args, ctx) -> {"context": str,
"extra_kwargs": dict}``; ``ctx`` holds only the declared needs; JSON only.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.report import (
    ExecError,
    ExecutionResult,
    Limits,
)
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.surface import (
    BANNED_BUILTINS,
    HIDDEN,
    STDLIB_PURE,
)
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.ports import Clock, IdGen, ToolExecutor
from control_plane.connectors.sandbox.base import Sandbox

logger = logging.getLogger(__name__)

#: The adapter's own fixed text for an unreachable service (nothing internal).
CONNECT_FAILED = "Failed to connect to sandbox executor service"
MARKER_PREFIX = "\x01ADAPTIVE-RESULT:"

HARNESS = r"""
import base64, builtins, contextlib, importlib, io, json, os, sys, threading, time
import traceback, types

_payload = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
# The tool shares this process: a read-only attribute walk (str.format) can print
# the process environment, so it holds no secrets by the time tool code runs.
_env = getattr(os, "env" + "iron")
_env.clear()
_started = time.monotonic()
_lock = threading.Lock()
_sent = []


class _BadOutput(Exception):
    pass


class _Capture(io.StringIO):
    def __init__(self, cap):
        io.StringIO.__init__(self)
        self._cap = cap

    def write(self, text):
        room = self._cap - self.tell()
        if room > 0:
            io.StringIO.write(self, text[:room])
        return len(text)


def _make_emit(marker):
    def emit(result):
        # One result line, once: whoever gets here first (the run, or the
        # watchdog) wins. os.write bypasses any buffering a tool could touch.
        with _lock:
            if _sent:
                return
            _sent.append(1)
            line = "\n" + marker + json.dumps(result, ensure_ascii=True) + "\n"
            os.write(1, line.encode("ascii"))
    return emit


_seen_rss = [0]


def _peak_rss_bytes():
    # Linux: ru_maxrss survives fork+exec, so a child of a big process starts out
    # with the PARENT's peak and would be killed as "over the limit" before it ran.
    # The child's own memory is its current resident set, read each poll; the peak
    # is the largest value seen. Elsewhere (macOS) ru_maxrss is per process.
    try:
        with open("/proc/self/statm") as handle:
            pages = int(handle.read().split()[1])
        _seen_rss[0] = max(_seen_rss[0], pages * os.sysconf("SC_PAGE_SIZE"))
        return _seen_rss[0]
    except Exception:
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return 0
    return peak if sys.platform == "darwin" else peak * 1024


def _watchdog(emit, timeout_s, memory_bytes):
    # Runs beside the tool: a memory or time overrun ends the process with a
    # clear reason even where the sandbox has no limit of its own.
    while True:
        time.sleep(0.02)
        if memory_bytes and _peak_rss_bytes() > memory_bytes:
            emit({"ok": False, "error": {"kind": "memory", "message": "the tool used more than %d MB" % (memory_bytes // 1048576), "line": None}})
            os._exit(1)
        if timeout_s and time.monotonic() - _started > timeout_s:
            emit({"ok": False, "error": {"kind": "timeout", "message": "the tool ran longer than %.1f s" % timeout_s, "line": None}})
            os._exit(1)


_allowed = frozenset(_payload["allowed"])
_hidden = {k: frozenset(v) for k, v in _payload["hidden"].items()}
_proxies = {}


def _public(real, name):
    # The module as a tool sees it: public, non-module names only.
    view = types.ModuleType(name)
    skip = _hidden.get(name, ())
    for key in dir(real):
        if key.startswith("_") or key in skip:
            continue
        value = getattr(real, key)
        if not isinstance(value, types.ModuleType):
            setattr(view, key, value)
    return view


def _guard(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in _allowed:
        raise ImportError("import of %r is not allowed in a tool" % (name,))
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        part = ".".join(parts[:i])
        if part not in _proxies:
            if part in _allowed:
                _proxies[part] = _public(importlib.import_module(part), part)
            else:
                _proxies[part] = types.ModuleType(part)
        if i > 1:
            setattr(_proxies[".".join(parts[: i - 1])], parts[i - 1], _proxies[part])
    return _proxies[name] if fromlist else _proxies[parts[0]]


def _namespace():
    banned = set(_payload["banned_builtins"]) | {"__loader__", "__spec__"}
    safe = {k: v for k, v in vars(builtins).items() if k not in banned}
    safe["__import__"] = _guard
    return {"__name__": "adaptive_tool", "__builtins__": safe}


def _main():
    marker = _payload["marker"]
    emit = _make_emit(marker)
    threading.Thread(
        target=_watchdog,
        args=(emit, _payload["timeout_s"], _payload["memory_bytes"]),
        daemon=True,
    ).start()
    printed = _Capture(_payload["stdout_cap"])

    def fail(kind, error):
        line = None
        for frame in traceback.extract_tb(error.__traceback__):
            if frame.filename == "<tool>":
                line = frame.lineno
        message = type(error).__name__ + ": " + str(error)
        emit({"ok": False, "error": {"kind": kind, "message": message[:600], "line": line}})

    try:
        ns = _namespace()
        code = compile(_payload["code"], "<tool>", "exec")
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            exec(code, ns)
            out = ns["run"](_payload["args"], _payload["ctx"])
        if not isinstance(out, dict) or not isinstance(out.get("context"), str):
            raise _BadOutput("run must return a dict with a string 'context'")
        extra = out.get("extra_kwargs", {})
        if not isinstance(extra, dict) or set(out) - {"context", "extra_kwargs"}:
            raise _BadOutput("run may return only 'context' (str) and 'extra_kwargs' (dict)")
        if len(out["context"]) > _payload["max_context_chars"]:
            raise _BadOutput("context is %d chars; the hard limit is %d" % (len(out["context"]), _payload["max_context_chars"]))
        result = {"ok": True, "context": out["context"], "extra_kwargs": extra, "stdout": printed.getvalue()}
        text = json.dumps(result, ensure_ascii=True)
        if len(text) > _payload["max_result_chars"]:
            raise _BadOutput("result is %d chars; the limit is %d" % (len(text), _payload["max_result_chars"]))
        emit(result)
    except BaseException as error:
        fail("bad_output" if isinstance(error, _BadOutput) else "exception", error)


_main()
"""


def build_script(
    version: ToolVersion,
    args: Mapping[str, Any],
    ctx: Mapping[str, Any],
    marker: str,
    limits: Limits,
    allowed: frozenset[str] = STDLIB_PURE,
) -> str:
    payload = canonical_json(
        {
            "code": version.code,
            "args": args,
            "ctx": ctx,
            "marker": marker,
            "stdout_cap": limits.max_stdout_chars,
            # a context over 5x the soft limit is refused by the host anyway
            "max_context_chars": limits.max_context_chars * 5,
            "max_result_chars": limits.max_context_chars * 5
            + limits.max_extra_chars
            + limits.max_stdout_chars
            + 1_000,
            "timeout_s": max(0.5, limits.timeout_s - 0.3),
            "memory_bytes": limits.max_memory_mb * 1_048_576,
            "allowed": sorted(allowed),
            "hidden": {name: sorted(v) for name, v in HIDDEN.items()},
            "banned_builtins": sorted(BANNED_BUILTINS),
        }
    )
    encoded = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    return HARNESS.replace("__PAYLOAD__", encoded)


class SandboxToolExecutor(ToolExecutor):
    """Runs a version in ``sandbox`` (any ``Sandbox`` plug)."""

    def __init__(
        self,
        sandbox: Sandbox,
        clock: Clock,
        ids: IdGen,
        allowed_imports: frozenset[str] = STDLIB_PURE,
    ) -> None:
        self.sandbox = sandbox
        self.clock = clock
        self.ids = ids
        self.allowed_imports = allowed_imports

    async def execute(
        self,
        version: ToolVersion,
        args: Mapping[str, Any],
        ctx: Mapping[str, Any],
        limits: Limits,
    ) -> ExecutionResult:
        started = time.perf_counter()
        marker = MARKER_PREFIX + self.ids.new_id() + ":"

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        try:
            script = build_script(
                version, args, ctx, marker, limits, self.allowed_imports
            )
        except (TypeError, ValueError) as error:
            return ExecutionResult.failure(
                ExecError("invalid_args", f"arguments are not JSON: {error}")
            )
        try:
            # data_tar_base64="" sends no data directory to the sandbox.
            code, output = await self.sandbox.run(
                script, timeout=limits.timeout_s, data_tar_base64=""
            )
        except Exception as error:  # a plug must not raise, but fail closed if it does
            return ExecutionResult.failure(
                ExecError("sandbox", f"sandbox failed: {type(error).__name__}"),
                elapsed(),
            )
        parsed = _parse(output, marker)
        if parsed is None:
            text = (output or "").strip()
            kind = "timeout" if "timed out" in text.lower() else "sandbox"
            hint = (
                f"the run exceeded {limits.timeout_s:g}s; make it faster"
                if kind == "timeout"
                else ""
            )
            if kind == "sandbox" and text != CONNECT_FAILED:
                # the service's own text (hosts, paths, stack traces) is for
                # operators, not for the model's context
                logger.warning("sandbox run failed (exit %s): %s", code, text[-2000:])
                text = f"the sandbox could not run the tool (exit {code})"
            return ExecutionResult.failure(
                ExecError(
                    kind, text[-400:] or f"sandbox exited with {code}", hint=hint
                ),
                elapsed(),
            )
        return _result(parsed, limits, elapsed())


def _parse(output: str, marker: str) -> Optional[dict[str, Any]]:
    """The last marked line's JSON (a tool can print, but the nonce is secret)."""
    for line in reversed((output or "").splitlines()):
        if line.startswith(marker):
            try:
                value = json.loads(line[len(marker) :])
            except ValueError:
                return None
            return value if isinstance(value, dict) else None
    return None


def _result(
    parsed: dict[str, Any], limits: Limits, duration_ms: int
) -> ExecutionResult:
    if not parsed.get("ok"):
        error = parsed.get("error") or {}
        kind = (
            error.get("kind")
            if error.get("kind") in ("exception", "bad_output", "memory", "timeout")
            else "exception"
        )
        line = error.get("line") if isinstance(error.get("line"), int) else None
        return ExecutionResult.failure(
            ExecError(kind, str(error.get("message", "tool failed")), line), duration_ms
        )
    context, extra = parsed.get("context"), parsed.get("extra_kwargs", {})
    if not isinstance(context, str) or not isinstance(extra, dict):
        return ExecutionResult.failure(
            ExecError(
                "bad_output", "result must be {context: str, extra_kwargs: dict}"
            ),
            duration_ms,
        )
    if len(json.dumps(extra)) > limits.max_extra_chars:
        return ExecutionResult.failure(
            ExecError(
                "bad_output",
                f"extra_kwargs is larger than {limits.max_extra_chars} chars",
                hint="return less",
            ),
            duration_ms,
        )
    if len(context) > limits.max_context_chars * 5:
        return ExecutionResult.failure(
            ExecError(
                "bad_output", "context is far over the output limit", hint="return less"
            ),
            duration_ms,
        )
    return ExecutionResult(
        ok=True,
        context=context,
        extra_kwargs=extra,
        duration_ms=duration_ms,
        stdout=str(parsed.get("stdout", "")),
    )


__all__ = ["HARNESS", "MARKER_PREFIX", "SandboxToolExecutor", "build_script"]
