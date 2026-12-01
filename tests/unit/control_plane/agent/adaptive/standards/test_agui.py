"""AG-UI against its primary sources: the official Python SDK models and the official
TypeScript client (``@ag-ui/client`` HttpAgent) consuming our stream over HTTP.

Primary sources: github.com/ag-ui-protocol/ag-ui (docs ``concepts/events.mdx`` and
``concepts/interrupts.mdx``; ``ag-ui-protocol`` 1.0.0 on PyPI; ``@ag-ui/client`` 1.0.4).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from ag_ui.core import Event
from ag_ui.encoder import EventEncoder
from node_support import run_node
from pydantic import TypeAdapter
from support import CATALOG, surface

from control_plane.agent.adaptive.domain.declarative import canonical
from control_plane.agent.adaptive.ui.mcp_apps import McpAppSpec
from control_plane.agent.adaptive.wire_agui import (
    A2uiTap,
    AguiEncoder,
    resume_decisions,
)

EVENT = TypeAdapter(Event)
HTML = "<!DOCTYPE html><html><head></head><body><p id=x>hi</p></body></html>"


def native(kind, **data):
    return {"event_type": kind, "message": {"type": "ai", "data": data}}


def artifact(ident, kind, source, version=1, **extra):
    return {
        "event_type": "ui_artifact",
        "artifact_id": ident,
        "kind": kind,
        "source": source,
        "tokens_used": [],
        "version": version,
        **extra,
    }


def rich_run(thread="th", run="r1", state=None, approval=False):
    """A whole adaptive run as our encoder wires it."""
    enc = AguiEncoder(thread, run, state=state)
    tap = A2uiTap(CATALOG)
    events = [
        native(
            "reasoning_start", content=[{"type": "reasoning", "id": "x", "summary": []}]
        ),
        native(
            "reasoning_delta",
            content=[{"type": "reasoning", "summary": [{"text": "thinking"}]}],
        ),
        native("content_delta", content=[{"type": "text", "text": "Hel"}]),
        native("content_delta", content=[{"type": "text", "text": "lo"}]),
        native(
            "tool_call",
            tool_calls=[{"id": "c1", "name": "tool", "args": {"op": "create"}}],
        ),
        native("tool_result", content='{"ok": true}', tool_call_id="c1"),
        {
            "event_type": "adaptive_tool",
            "op": "create",
            "outcome": "ok",
            "tool": {"name": "orders", "version": 1, "status": "active"},
        },
        tap.annotate(artifact("orders", "declarative", canonical(surface()))),
        artifact("card", "html", "<p>x</p>"),
        artifact("view", "mcp_app", McpAppSpec(HTML).to_source()),
        tap.annotate(
            artifact(
                "orders",
                "declarative",
                canonical(
                    surface(
                        data={"total": 7, "region": "west"},
                    )
                ),
                version=2,
                mutates="orders",
            )
        ),
        {
            "event_type": "adaptive_catalog",
            "tools": [{"name": "orders", "description": "d", "version": 1}],
        },
    ]
    if approval:
        events.append(
            {
                "event_type": "adaptive_approval_request",
                "approval_id": "ap-1",
                "tool": {"name": "send", "version": 1, "hash": "h"},
                "capabilities": ["io.mediated"],
                "summary": "Send the report?",
                "expires_at": 1_900_000_000_000,
            }
        )
    out = enc.start()
    for event in events:
        out += enc.encode(event)
    out += enc.finish()
    return out


class TestSdkModels:
    def test_every_event_we_emit_is_a_valid_sdk_event_and_loses_nothing(self):
        encoder = EventEncoder()
        for approval in (False, True):
            for event in rich_run(approval=approval):
                model = EVENT.validate_python(event)
                dumped = model.model_dump(by_alias=True, exclude_none=True, mode="json")
                # a field the SDK model does not know would be dropped here
                assert set(event) <= set(dumped), (
                    event["type"],
                    set(event) - set(dumped),
                )
                assert encoder.encode(model).startswith("data: ")

    def test_run_finished_carries_thread_run_and_an_outcome(self):
        done = [e for e in rich_run() if e["type"] == "RUN_FINISHED"]
        assert done[0]["threadId"] == "th" and done[0]["runId"] == "r1"
        assert done[0]["outcome"] == {"type": "success"}
        assert EVENT.validate_python(done[0]).thread_id == "th"

    def test_no_invented_names_are_left(self):
        events = rich_run(approval=True)
        assert not [e for e in events if e["type"] == "CUSTOM"]
        kinds = {e["activityType"] for e in events if e["type"] == "ACTIVITY_SNAPSHOT"}
        assert kinds == {"a2ui-surface", "mcp-apps"}

    def test_the_interrupt_follows_the_spec(self):
        events = rich_run(approval=True)
        types = [e["type"] for e in events]
        # state and messages travel before the interrupting RUN_FINISHED; then nothing
        assert types[-3:] == ["STATE_SNAPSHOT", "MESSAGES_SNAPSHOT", "RUN_FINISHED"]
        outcome = events[-1]["outcome"]
        assert outcome["type"] == "interrupt"
        interrupt = outcome["interrupts"][0]
        assert interrupt["id"] == "ap-1"
        assert interrupt["reason"] == "adaptive:tool_approval"  # <framework>:<name>
        assert interrupt["responseSchema"]["required"] == ["approved"]
        assert interrupt["expiresAt"].endswith("Z")
        roles = [m["role"] for m in events[-2]["messages"]]
        assert "assistant" in roles and "tool" in roles
        assert events[-3]["snapshot"]["adaptive"]["tools"]["orders"]

    def test_a_later_run_keeps_the_artifacts_of_earlier_ones(self):
        earlier = {
            "card": {
                "artifact_id": "card",
                "kind": "html",
                "source": "<p>",
                "version": 1,
            }
        }
        enc = AguiEncoder("t", "r2", artifacts=earlier)
        out = enc.encode({"event_type": "adaptive_catalog", "tools": []})
        assert out[1]["delta"][0]["value"]["artifacts"]["card"]["kind"] == "html"

    def test_a_finished_run_emits_nothing_more(self):
        enc = AguiEncoder("t", "r")
        enc.encode({"event_type": "adaptive_approval_request", "approval_id": "a"})
        # the request does not cut the run: the model may still speak
        assert enc.encode(native("content_delta", content="x"))
        ended = enc.finish()
        assert ended[-1]["outcome"]["type"] == "interrupt"
        assert enc.encode(native("content_delta", content="x")) == []
        assert enc.finish() == []

    def test_resume_entries_are_read_as_decisions(self):
        decisions = resume_decisions(
            [
                {
                    "interruptId": "a",
                    "status": "resolved",
                    "payload": {"approved": True},
                },
                {
                    "interruptId": "b",
                    "status": "resolved",
                    "payload": {"approved": False},
                },
                {"interruptId": "c", "status": "cancelled"},
                {
                    "interruptId": "d",
                    "status": "resolved",
                    "payload": {"approved": "yes"},
                },
                {"status": "resolved"},
            ]
        )
        assert {d["approval_id"]: d["approved"] for d in decisions} == {
            "a": True,
            "b": False,
            "c": False,
            "d": False,
        }

    def test_json_patch_paths_are_escaped(self):
        enc = AguiEncoder("t", "r")
        enc.encode(artifact("a", "html", "<p>"))
        out = enc.encode(
            {
                "event_type": "adaptive_tool",
                "op": "create",
                "outcome": "ok",
                "tool": {"name": "we/ird~name", "version": 1},
            }
        )
        assert out[0]["delta"][0]["path"] == "/adaptive/tools/we~1ird~0name"


class Endpoint:
    """An HTTP endpoint speaking AG-UI over SSE: each POST answers with the next
    scripted run, built with the thread and run ids the client sent."""

    def __init__(self, runs):
        self.runs, self.bodies = list(runs), []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                endpoint.bodies.append(body)
                events = endpoint.runs[len(endpoint.bodies) - 1](body)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.end_headers()
                for event in events:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/agent"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint():
    made = []

    def make(runs):
        made.append(Endpoint(runs))
        return made[-1]

    yield make
    for item in made:
        item.close()


class TestRealClient:
    def test_the_official_client_consumes_a_whole_run(self, endpoint):
        server = endpoint(
            [lambda body: rich_run(body["threadId"], body["runId"], body.get("state"))]
        )
        out = run_node(
            "agui_client.mjs",
            {"url": server.url, "messages": [], "state": {}, "runs": [{}]},
        )["runs"][0]
        assert out["error"] is None, out
        assert out["events"][0] == "RUN_STARTED" and out["events"][-1] == "RUN_FINISHED"
        adaptive = out["state"]["adaptive"]
        assert set(adaptive["artifacts"]) == {"orders", "card", "view"}
        assert adaptive["artifacts"]["orders"]["version"] == 2
        assert adaptive["tools"]["orders"]["description"] == "d"
        by_id = {m["id"]: m for m in out["messages"]}
        surface_msg = by_id["a2ui-surface-orders"]
        assert surface_msg["role"] == "activity"
        assert surface_msg["activityType"] == "a2ui-surface"
        ops = surface_msg["content"]["a2ui_operations"]
        assert [next(k for k in o if k != "version") for o in ops] == [
            "createSurface",
            "updateDataModel",
        ]
        assert by_id["mcp-apps-view"]["content"]["resourceUri"] == "ui://adaptive/view"
        roles = [m["role"] for m in out["messages"]]
        assert "assistant" in roles and "tool" in roles and "reasoning" in roles
        assert out["pendingInterrupts"] == []

    def test_the_clients_own_state_is_kept(self, endpoint):
        server = endpoint(
            [
                lambda body: rich_run(
                    body["threadId"], body["runId"], state=body.get("state")
                )
            ]
        )
        out = run_node(
            "agui_client.mjs",
            {"url": server.url, "state": {"theme": "dark"}, "runs": [{}]},
        )["runs"][0]
        assert out["error"] is None, out
        assert out["state"]["theme"] == "dark"
        assert "orders" in out["state"]["adaptive"]["artifacts"]

    def test_without_the_clients_state_other_keys_are_not_clobbered(self, endpoint):
        server = endpoint([lambda body: rich_run(body["threadId"], body["runId"])])
        out = run_node(
            "agui_client.mjs",
            {"url": server.url, "state": {"theme": "dark"}, "runs": [{}]},
        )["runs"][0]
        assert out["error"] is None, out
        assert out["state"]["theme"] == "dark"

    def test_interrupt_then_resume_round_trip(self, endpoint):
        def second(body):
            enc = AguiEncoder(body["threadId"], body["runId"])
            out = enc.start()
            out += enc.encode(native("content_delta", content="sent"))
            return out + enc.finish()

        server = endpoint(
            [
                lambda body: rich_run(body["threadId"], body["runId"], approval=True),
                second,
            ]
        )
        result = run_node(
            "agui_client.mjs",
            {
                "url": server.url,
                "runs": [
                    {},
                    {
                        "resume": {
                            "ap-1": {
                                "status": "resolved",
                                "payload": {"approved": True},
                            }
                        }
                    },
                ],
            },
        )["runs"]
        first, again = result
        assert first["error"] is None, first
        assert [i["id"] for i in first["pendingInterrupts"]] == ["ap-1"]
        assert again["error"] is None, again
        assert again["pendingInterrupts"] == []
        sent = server.bodies[1]
        decisions = resume_decisions(sent["resume"])
        assert decisions == [
            {"approval_id": "ap-1", "status": "resolved", "approved": True}
        ]
        assert sent["threadId"] == server.bodies[0]["threadId"]

    def test_the_client_rejects_a_broken_stream(self, endpoint):
        """Proof the client is a judge: an event after RUN_FINISHED fails the run."""

        def bad(body):
            out = AguiEncoder(body["threadId"], body["runId"])
            events = out.start() + out.finish()
            events.append(
                {"type": "TEXT_MESSAGE_START", "messageId": "m", "role": "assistant"}
            )
            return events

        server = endpoint([bad])
        out = run_node("agui_client.mjs", {"url": server.url, "runs": [{}]})["runs"][0]
        assert out["error"]
