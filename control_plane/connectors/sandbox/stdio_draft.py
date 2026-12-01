"""The host side of the draft sandbox channel, shared by every adapter.

``StdioDraftSandbox`` starts the runner (``draft_runner.py``) as a process,
sends it the files and arguments on stdin, and mediates its single JSON-line
channel: each ``io`` line goes to the ``Mediator``, the reply goes back. Only
lines carrying the run's nonce prefix are protocol; all else is junk that
counts against the output cap. The host enforces, whatever the tool does:

- an overall timeout (the process is killed, and for a container removed),
- a cap on total output bytes and on the length of one line (kill on breach),
- a cap on mediated requests (``max_requests``; the next one ends the run),
- a mediator that raises is answered with a failure, never a crash.

Adapters only say HOW to start the process (``command``) and how to make sure it
is gone (``cleanup``): ``DockerDraftSandbox`` (the boundary) and a plain
subprocess fake for tests (not a boundary).
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from abc import abstractmethod
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from control_plane.connectors.sandbox.draft import (
    DraftRunResult,
    DraftSandbox,
    IoRequest,
    IoResponse,
    Mediator,
)

PREFIX = "\x01JC "
RUNNER_SOURCE = Path(__file__).with_name("draft_runner.py").read_text("utf-8")
MAX_LINE = 1_000_000
MAX_OUTPUT_BYTES = 4_000_000
MAX_STDERR = 8_000
MAX_RESULT_CHARS = 1_000_000


class StdioDraftSandbox(DraftSandbox):
    """A ``DraftSandbox`` over any process that speaks the runner protocol."""

    def __init__(
        self,
        *,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
        stdout_cap: int = 4_000,
    ) -> None:
        self.max_output_bytes = max_output_bytes
        self.stdout_cap = stdout_cap
        self.runs = 0

    @abstractmethod
    def command(self, name: str) -> list[str]:
        """The argv that starts the runner (``name`` identifies the run)."""

    async def cleanup(self, name: str, process: asyncio.subprocess.Process) -> None:
        """Make sure nothing of the run is left (default: kill the process)."""
        try:
            process.kill()
        except ProcessLookupError:
            pass

    def spawn_env(self) -> Optional[Mapping[str, str]]:
        """The environment of the host-side process (None: inherit)."""
        return None

    async def run(
        self,
        *,
        mode: Literal["describe", "test", "invoke"],
        files: Mapping[str, str],
        operation: Optional[str],
        args: Any,
        mediate: Mediator,
        timeout_s: float,
        max_requests: int,
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> DraftRunResult:
        self.runs += 1
        started = time.perf_counter()
        nonce = secrets.token_hex(8)
        name = f"harness-draft-{nonce}"
        requests: list[IoRequest] = []
        stderr_parts: list[str] = []

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        if "main.py" not in files:
            return DraftRunResult(False, error="files must include main.py")
        try:
            first = json.dumps(
                {
                    "nonce": nonce,
                    "mode": mode,
                    "files": dict(files),
                    "operation": operation,
                    "args": args,
                    "ctx": dict(ctx or {}),
                    "stdout_cap": self.stdout_cap,
                },
                ensure_ascii=True,
            )
        except (TypeError, ValueError) as error:
            return DraftRunResult(False, error=f"arguments are not JSON: {error}")
        try:
            process = await asyncio.create_subprocess_exec(
                *self.command(name),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=MAX_LINE,
                env=self.spawn_env(),
                start_new_session=True,
            )
        except (OSError, ValueError) as error:  # no docker, no image: fail closed
            return DraftRunResult(
                False, error=f"sandbox unavailable: {type(error).__name__}: {error}"
            )

        async def drain_stderr() -> None:
            assert process.stderr is not None
            try:
                while chunk := await process.stderr.read(4096):
                    if sum(map(len, stderr_parts)) < MAX_STDERR:
                        stderr_parts.append(chunk.decode("utf-8", "replace"))
            except Exception:
                return

        stderr_task = asyncio.create_task(drain_stderr())
        try:
            outcome = await asyncio.wait_for(
                self._converse(process, first, nonce, mediate, max_requests, requests),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            outcome = DraftRunResult(
                False,
                error=f"timed out after {timeout_s:g}s",
                timed_out=True,
            )
        except Exception as error:  # a channel fault is a failed run, not a crash
            outcome = DraftRunResult(False, error=f"channel failed: {error}")
        finally:
            await self.cleanup(name, process)
            try:
                await asyncio.wait_for(process.wait(), 5)
            except asyncio.TimeoutError:
                pass
            stderr_task.cancel()
        return DraftRunResult(
            ok=outcome.ok,
            output=outcome.output,
            error=outcome.error,
            timed_out=outcome.timed_out,
            requests=tuple(requests),
            stderr="".join(stderr_parts)[:MAX_STDERR],
            duration_ms=elapsed(),
        )

    async def _converse(
        self,
        process: asyncio.subprocess.Process,
        first: str,
        nonce: str,
        mediate: Mediator,
        max_requests: int,
        requests: list[IoRequest],
    ) -> DraftRunResult:
        assert process.stdin is not None and process.stdout is not None
        prefix = (PREFIX + nonce + " ").encode()
        total = 0
        process.stdin.write(first.encode() + b"\n")
        await process.stdin.drain()
        while True:
            try:
                line = await process.stdout.readline()
            except (asyncio.LimitOverrunError, ValueError):
                return DraftRunResult(False, error="output line too long (killed)")
            if not line:
                return DraftRunResult(
                    False, error="the sandbox exited without a result"
                )
            total += len(line)
            if total > self.max_output_bytes:
                return DraftRunResult(
                    False,
                    error=f"output exceeded {self.max_output_bytes} bytes (killed)",
                )
            if not line.startswith(prefix):
                continue  # junk: not protocol
            try:
                message = json.loads(line[len(prefix) :])
            except ValueError:
                return DraftRunResult(False, error="malformed protocol line")
            kind = message.get("t") if isinstance(message, dict) else None
            if kind == "result":
                return self._result(message)
            if kind != "io" or not isinstance(message.get("req"), dict):
                return DraftRunResult(False, error="unknown protocol message")
            if len(requests) >= max_requests:
                return DraftRunResult(
                    False, error=f"more than {max_requests} requests (killed)"
                )
            reply = await self._mediate(message, mediate, requests)
            process.stdin.write(json.dumps(reply, ensure_ascii=True).encode() + b"\n")
            await process.stdin.drain()

    @staticmethod
    def _result(message: Mapping[str, Any]) -> DraftRunResult:
        if not message.get("ok"):
            error = message.get("error") or {}
            line = error.get("line")
            where = f" (line {line})" if isinstance(line, int) else ""
            return DraftRunResult(
                False,
                output={"stdout": message.get("stdout", "")},
                error=f"{error.get('message', 'tool failed')}{where}",
            )
        output = message.get("output")
        if len(json.dumps(output, default=str)) > MAX_RESULT_CHARS:
            return DraftRunResult(False, error="the result is too large")
        return DraftRunResult(True, output=output)

    @staticmethod
    async def _mediate(
        message: Mapping[str, Any], mediate: Mediator, requests: list[IoRequest]
    ) -> dict[str, Any]:
        raw = message["req"]
        try:
            request = IoRequest(
                method=str(raw.get("method", "")),
                path=str(raw.get("path", "")),
                query=raw.get("query") if isinstance(raw.get("query"), dict) else {},
                headers=raw.get("headers")
                if isinstance(raw.get("headers"), dict)
                else {},
                body=raw.get("body"),
                host=str(raw.get("host") or ""),
            )
        except Exception:
            return {
                "id": message.get("id"),
                "status": 0,
                "body": {"error": "bad request"},
            }
        requests.append(request)
        try:
            response = await mediate(request, {"index": len(requests)})
        except Exception as error:
            response = IoResponse(
                0, {"error": "mediation_failed", "message": type(error).__name__}
            )
        return {
            "id": message.get("id"),
            "status": response.status,
            "body": response.body,
            "outcome": response.outcome,
        }


__all__ = ["RUNNER_SOURCE", "StdioDraftSandbox"]
