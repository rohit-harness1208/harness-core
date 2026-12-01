"""Reference MCP Apps host harness: two real HTTP origins and our Python server half.

- the HOST origin serves ``host.html`` / ``host.js`` and the JSON API the page calls
  (``/api/session``, ``/api/rpc``, ``/api/notify``, ``/api/effects``); every View message
  is decided by ``AppBridge`` (policy, tool gate, effects), the page only moves it;
- the SANDBOX origin (another port, so another origin) serves ``sandbox.html`` with the
  ``Content-Security-Policy`` and ``Permissions-Policy`` computed by ``mcp_apps.csp_header``
  / ``permission_policy`` from the resource's declared ``_meta.ui`` (the spec's sandbox
  proxy rules), plus any extra static files a test registers (``extra``).

A real headless Chromium (``drive.mjs``, playwright-core) renders and drives it. This is
test infrastructure: it proves our server half works behind a browser host that follows the
spec's security model, it is not a production host.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qs, urlsplit

from control_plane.agent.adaptive.ui import mcp_apps as m
from control_plane.agent.adaptive.ui.mcp_apps_bridge import AppBridge
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy

HERE = Path(__file__).parent


class Session:
    def __init__(self, bridge: AppBridge, spec: m.McpAppSpec) -> None:
        self.bridge = bridge
        self.spec = spec
        self.seen = 0  # effects already delivered to the page


class HostHarness:
    def __init__(
        self, *, extra_sandbox_files: Optional[Mapping[str, tuple[str, str]]] = None
    ) -> None:
        self.sessions: dict[str, Session] = {}
        #: path -> (content-type, body) served by the SANDBOX origin (e.g. a View library)
        self.extra = dict(extra_sandbox_files or {})
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._servers: list[ThreadingHTTPServer] = []
        self.host_origin = ""
        self.sandbox_origin = ""
        self.sandbox_port = 0

    # ------------------------------------------------------------ lifecycle

    def start(self) -> HostHarness:
        self._thread.start()
        host = self._serve(self._host_handler())
        sandbox = self._serve(self._sandbox_handler())
        self.host_origin = f"http://127.0.0.1:{host.server_port}"
        # "localhost" vs "127.0.0.1": different hosts, so different origins even on one
        # machine, in addition to the different port
        self.sandbox_port = sandbox.server_port
        self.sandbox_origin = f"http://localhost:{sandbox.server_port}"
        return self

    def stop(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)

    def _serve(self, handler: type) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self._servers.append(server)
        return server

    def run(self, coro: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(30)

    # ------------------------------------------------------------- sessions

    def add(
        self,
        sid: str,
        source: Any,
        *,
        policy: Optional[McpAppPolicy] = None,
        call_tool: Optional[Callable[..., Any]] = None,
        endpoint: Optional[m.McpAppsEndpoint] = None,
        tool: Optional[Mapping[str, Any]] = None,
    ) -> Session:
        spec = m.parse_source(source)
        bridge = AppBridge(
            sid,
            spec,
            policy,
            endpoint=endpoint,
            call_tool=call_tool,
            tool=tool or {"name": sid, "inputSchema": {"type": "object"}},
        )
        self.sessions[sid] = Session(bridge, spec)
        return self.sessions[sid]

    # ------------------------------------------------------------- handlers

    def _host_handler(self) -> type:
        harness = self

        class Host(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                pass

            def _send(self, status: int, ctype: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("content-type", ctype)
                self.send_header("content-length", str(len(body)))
                self.send_header("cache-control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, value: Any, status: int = 200) -> None:
                self._send(status, "application/json", json.dumps(value).encode())

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                if path in ("/", "/host.html"):
                    return self._send(
                        200, "text/html", (HERE / "host.html").read_bytes()
                    )
                if path == "/host.js":
                    return self._send(
                        200, "text/javascript", (HERE / "host.js").read_bytes()
                    )
                if path == "/config.js":
                    cfg = json.dumps(
                        {
                            "sandboxOrigin": harness.sandbox_origin,
                            "sandboxPort": harness.sandbox_port,
                        }
                    )
                    return self._send(
                        200, "text/javascript", f"window.HOST_CONFIG={cfg};".encode()
                    )
                if path.startswith("/api/session/"):
                    session = harness.sessions[path.rsplit("/", 1)[1]]
                    spec = session.spec
                    meta = spec.ui_meta()
                    return self._json(
                        {
                            "html": spec.html,
                            "csp": meta.get("csp", {}),
                            "permissions": meta.get("permissions", {}),
                            "allow": m.permission_policy(spec.permissions),
                            "sandbox": m.SANDBOX,
                            "prefersBorder": spec.prefers_border,
                            "domain": spec.domain,
                        }
                    )
                if path.startswith("/api/effects/"):
                    session = harness.sessions[path.rsplit("/", 1)[1]]
                    return self._json(
                        [
                            {"kind": e.kind, "data": dict(e.data)}
                            for e in session.bridge.effects
                        ]
                    )
                self._send(404, "text/plain", b"not found")

            def do_POST(self) -> None:
                size = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                session = harness.sessions[body["sid"]]
                bridge = session.bridge
                if self.path == "/api/rpc":
                    response = harness.run(bridge.handle(body["message"]))
                    fresh = bridge.effects[session.seen :]
                    session.seen = len(bridge.effects)
                    return self._json(
                        {
                            "response": response,
                            "effects": [
                                {"kind": e.kind, "data": dict(e.data)} for e in fresh
                            ],
                        }
                    )
                if self.path == "/api/notify":
                    kind, params = body["kind"], body.get("params") or {}
                    try:
                        if kind == "tool_input":
                            message = bridge.tool_input(params)
                        elif kind == "tool_input_partial":
                            message = bridge.tool_input_partial(params)
                        elif kind == "tool_result":
                            message = bridge.tool_result(params)
                        elif kind == "tool_cancelled":
                            message = bridge.tool_cancelled(params.get("reason", ""))
                        elif kind == "host_context_changed":
                            message = bridge.host_context_changed(**params)
                        elif kind == "teardown":
                            message = bridge.teardown(
                                params["id"], params.get("reason")
                            )
                        else:
                            return self._json({"error": f"unknown kind {kind}"})
                    except RuntimeError as refusal:
                        return self._json({"error": str(refusal)})
                    return self._json({"message": message})
                self._send(404, "text/plain", b"not found")

        return Host

    def _sandbox_handler(self) -> type:
        harness = self

        class Sandbox(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                if parts.path == "/sandbox.html":
                    query = parse_qs(parts.query)
                    try:
                        csp = json.loads((query.get("csp") or ["{}"])[0])
                    except ValueError:
                        csp = {}
                    body = (HERE / "sandbox.html").read_bytes()
                    self.send_response(200)
                    self.send_header("content-type", "text/html")
                    # the spec's sandbox proxy rule: the View loads with the CSP of its
                    # declared domains (restrictive default when none)
                    self.send_header(
                        "content-security-policy",
                        m.csp_header(csp if isinstance(csp, dict) else {}),
                    )
                    self.send_header("content-length", str(len(body)))
                    self.send_header("cache-control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parts.path in harness.extra:
                    ctype, text = harness.extra[parts.path]
                    body = text.encode()
                    self.send_response(200)
                    self.send_header("content-type", ctype)
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        return Sandbox
