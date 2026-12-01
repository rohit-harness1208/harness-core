"""The program that runs INSIDE the draft sandbox (stdlib only, one file).

The host starts it with ``python -I -c <this file's text>`` and speaks to it
over stdin/stdout, one JSON object per line:

host -> runner, first line::

    {"nonce", "mode", "files": {"main.py": code}, "operation", "args", "ctx",
     "stdout_cap"}

runner -> host (protocol lines start with ``\\x01JC <nonce> `` so anything the
tool prints can not be mistaken for them)::

    {"t": "io", "id": n, "req": {method, path, query, headers, body, host}}
    {"t": "result", "ok": true, "output": ..., "stdout": "..."}
    {"t": "result", "ok": false, "error": {"kind", "message", "line"}}

host -> runner after an ``io`` line, one line: ``{"id", "status", "body",
"outcome"}``. The tool code gets ``ctx["io"].request(...)`` (synchronous) as
its only way out: the container has no network at all. Prints and stderr are
captured (capped) and returned with the result; they never reach the channel.

The tool's code is a Python module with ``def run(args, ctx)``. The module is
not trusted: the container is the boundary (see ``docker_draft.py``).
"""

from __future__ import annotations

import io
import json
import sys
import traceback

PREFIX = "\x01JC "


class _Capture(io.StringIO):
    def __init__(self, cap: int) -> None:
        super().__init__()
        self._cap = cap

    def write(self, text: str) -> int:
        room = self._cap - self.tell()
        if room > 0:
            super().write(text[:room])
        return len(text)


def main() -> None:
    channel_out, channel_in = sys.stdout, sys.stdin
    spec = json.loads(channel_in.readline())
    nonce = spec["nonce"]
    captured = _Capture(int(spec.get("stdout_cap", 4000)))
    counter = [0]

    def send(message: dict) -> None:
        channel_out.write(
            PREFIX + nonce + " " + json.dumps(message, ensure_ascii=True) + "\n"
        )
        channel_out.flush()

    class Io:
        """The one capability the tool holds: ask the host to make a request."""

        def request(self, method, path, query=None, headers=None, body=None, host=""):
            counter[0] += 1
            send(
                {
                    "t": "io",
                    "id": counter[0],
                    "req": {
                        "method": method,
                        "path": path,
                        "query": query or {},
                        "headers": headers or {},
                        "body": body,
                        "host": host,
                    },
                }
            )
            line = channel_in.readline()
            if not line:
                raise RuntimeError("the host closed the channel")
            return json.loads(line)

    sys.stdout = sys.stderr = captured
    try:
        namespace = {"__name__": "adaptive_tool"}
        exec(compile(spec["files"]["main.py"], "<tool>", "exec"), namespace)
        if spec.get("mode") == "describe":
            output = sorted(
                name
                for name, value in namespace.items()
                if callable(value) and not name.startswith("_")
            )
        else:
            context = dict(spec.get("ctx") or {})
            context["io"] = Io()
            output = namespace["run"](spec.get("args"), context)
        send(
            {
                "t": "result",
                "ok": True,
                "output": output,
                "stdout": captured.getvalue(),
            }
        )
    except BaseException as error:  # the tool is untrusted: report, never crash
        line = None
        for frame in traceback.extract_tb(error.__traceback__):
            if frame.filename == "<tool>":
                line = frame.lineno
        send(
            {
                "t": "result",
                "ok": False,
                "error": {
                    "kind": "exception",
                    "message": (type(error).__name__ + ": " + str(error))[:600],
                    "line": line,
                },
                "stdout": captured.getvalue(),
            }
        )


if __name__ == "__main__":
    main()
