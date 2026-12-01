"""Alternative serializations of the adaptive stream, selectable per request.

``session_metadata.adaptive_wire`` (all optional)::

    {"format": "ag-ui",            # also emit AG-UI events (default: native only)
     "surfaces": "a2ui"}           # add A2UI v1.0 messages to declarative ui_artifact events

- ``A2uiTap`` annotates a declarative ``ui_artifact`` event with the A2UI v1.0
  messages (``ui/a2ui.py``) that bring a renderer from the previous version.
- ``AguiEncoder`` maps our stream events to AG-UI events. Primary sources: the AG-UI
  docs and SDKs of github.com/ag-ui-protocol/ag-ui (python ``ag-ui-protocol`` 1.0.0,
  ``@ag-ui/client`` 1.0.4; event docs ``docs/concepts/events.mdx``, interrupts in
  ``docs/concepts/interrupts.mdx``), and the published A2UI/MCP Apps conventions of its
  middlewares (``a2ui-middleware``: activity ``a2ui-surface`` with
  ``content.a2ui_operations``; ``mcp-apps-middleware``: activity ``mcp-apps``). The
  runtime wraps each event as ``{"event_type": "agui", "agui": {...}}`` next to the native
  event (never instead: persistence needs the native stream); the HTTP layer unwraps
  ``agui`` for an AG-UI client.

Mapping (``type`` is the SCREAMING_SNAKE wire name):

==============================  ====================================================
ours                             AG-UI
==============================  ====================================================
run begin / end                  RUN_STARTED / RUN_FINISHED{outcome success} / RUN_ERROR
content_delta                    TEXT_MESSAGE_START, _CONTENT, _END
reasoning_start / _delta         REASONING_START, REASONING_MESSAGE_START/CONTENT/END, END
tool_call                        TOOL_CALL_START, TOOL_CALL_ARGS, TOOL_CALL_END
tool_result                      TOOL_CALL_RESULT
adaptive_tool / _catalog         STATE_DELTA on ``/adaptive/tools`` (state, not an event)
ui_artifact (every kind)         STATE_DELTA on ``/adaptive/artifacts/<id>``
ui_artifact, declarative+a2ui    + ACTIVITY_SNAPSHOT ``a2ui-surface`` {a2ui_operations}
ui_artifact, mcp_app             + ACTIVITY_SNAPSHOT ``mcp-apps`` {resourceUri, ...}
adaptive_approval_request        RUN_FINISHED{outcome: interrupt} after STATE_SNAPSHOT
                                 and MESSAGES_SNAPSHOT; resume via ``resume_decisions``
==============================  ====================================================

Not mapped: ``adaptive_tool`` rejections (the refusal is already in the tool result the
model and client see), token-level streaming of tool arguments (one ARGS event per
call), ``STEP_*`` events, ``ACTIVITY_DELTA`` (every activity is a full snapshot, with
``replace: true``).
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import time
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.declarative import Catalog
from control_plane.agent.adaptive.ui.a2ui import delete_message, surface_messages
from control_plane.agent.adaptive.ui.mcp_apps import SERVER_ID, resource_uri

A2UI_ACTIVITY = "a2ui-surface"
MCP_APPS_ACTIVITY = "mcp-apps"
APPROVAL_ACTIVITY = "adaptive-approval"
STATE_KEY = "adaptive"
INTERRUPT_REASON = "adaptive:tool_approval"
_META = ("event_type", "timestamp", "session_id", "run_id")


@dataclasses.dataclass(frozen=True)
class WireOptions:
    agui: bool = False
    a2ui: bool = False
    #: ``RunAgentInput.resume`` of an AG-UI client answering interrupts (the HTTP layer
    #: puts it at ``adaptive_wire.resume``); applied by ``apply_resume``
    resume: tuple[Any, ...] = ()

    @classmethod
    def from_metadata(cls, metadata: Any) -> WireOptions:
        raw = metadata.get("adaptive_wire") if isinstance(metadata, Mapping) else None
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            agui=str(raw.get("format", "")).lower() in ("ag-ui", "agui"),
            a2ui=str(raw.get("surfaces", "")).lower() == "a2ui",
            resume=tuple(raw["resume"]) if isinstance(raw.get("resume"), list) else (),
        )


class A2uiTap:
    """Adds ``a2ui`` (a list of A2UI v1.0 messages) to declarative ``ui_artifact``
    events of one run."""

    def __init__(self, catalog: Optional[Catalog] = None) -> None:
        self.catalog = catalog
        self._shown: dict[str, dict[str, Any]] = {}

    def annotate(self, event: Mapping[str, Any]) -> Mapping[str, Any]:
        if (
            event.get("event_type") != "ui_artifact"
            or event.get("kind") != "declarative"
        ):
            return event
        try:
            surface = json.loads(event["source"])
        except (KeyError, TypeError, ValueError):
            return event
        ident = str(event["artifact_id"])
        previous = self._shown.get(ident)
        messages: list[dict[str, Any]] = []
        evolved = event.get("mutates")
        if isinstance(evolved, str) and evolved != ident:
            messages.append(delete_message(evolved))  # replaced another surface
            self._shown.pop(evolved, None)
        if previous is None and evolved:
            # shown before this run: the renderer has it, we cannot diff, so
            # re-create it (A2UI forbids creating a surface that exists)
            messages.append(delete_message(ident))
        messages += surface_messages(
            ident, surface, previous=previous, catalog=self.catalog
        )
        self._shown[ident] = surface
        return {**event, "a2ui": messages}


def _now() -> int:
    return int(time.time() * 1000)


def _text(event: Mapping[str, Any]) -> str:
    content = ((event.get("message") or {}).get("data") or {}).get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "")
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "text"
        )
    return ""


def _reasoning(event: Mapping[str, Any]) -> str:
    content = ((event.get("message") or {}).get("data") or {}).get("content")
    if (
        not isinstance(content, list)
        or not content
        or not isinstance(content[0], Mapping)
    ):
        return ""
    summary = content[0].get("summary")
    if not isinstance(summary, list):
        return ""
    return "".join(p.get("text", "") for p in summary if isinstance(p, Mapping))


def _calls(event: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """``(id, name, args json)`` of the tool calls a ``tool_call`` event holds."""
    data = (event.get("message") or {}).get("data") or {}
    out = []
    for call in data.get("tool_calls") or []:
        if isinstance(call, Mapping) and call.get("id") and call.get("name"):
            out.append(
                (str(call["id"]), str(call["name"]), json.dumps(call.get("args") or {}))
            )
    if not out:
        for part in data.get("content") or []:
            if isinstance(part, Mapping) and part.get("type") == "function_call":
                args = part.get("arguments")
                out.append(
                    (
                        str(part.get("call_id") or part.get("id")),
                        str(part.get("name")),
                        args if isinstance(args, str) else json.dumps(args or {}),
                    )
                )
    return out


def pointer(*tokens: str) -> str:
    """RFC 6901 JSON Pointer from unescaped tokens."""
    return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens)


def iso(millis: Any) -> Optional[str]:
    if not isinstance(millis, (int, float)) or millis <= 0:
        return None
    moment = datetime.datetime.fromtimestamp(millis / 1000, datetime.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def resume_decisions(resume: Any) -> list[dict[str, Any]]:
    """The ``resume`` array of an AG-UI ``RunAgentInput`` as approval decisions:
    ``{approval_id, status, approved}`` (``approved`` is True only for a resolved entry
    whose payload says ``approved: true``; anything else, including ``cancelled``, is a
    denial). Identity and authority still come from the host: this only reads what the
    user answered. Not wired to the approval store yet (phase 1 requests none)."""
    out = []
    for item in resume if isinstance(resume, Sequence) else ():
        if not isinstance(item, Mapping) or not isinstance(
            item.get("interruptId"), str
        ):
            continue
        payload = item.get("payload")
        approved = (
            item.get("status") == "resolved"
            and isinstance(payload, Mapping)
            and payload.get("approved") is True
        )
        entry: dict[str, Any] = {
            "approval_id": item["interruptId"],
            "status": item.get("status"),
            "approved": approved,
        }
        if isinstance(payload, Mapping) and isinstance(payload.get("hash"), str):
            entry["hash"] = payload["hash"]
        out.append(entry)
    return out


async def apply_resume(
    desk: Any,
    resume: Any,
    *,
    tenant: str,
    by: str,
    aliases: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Resolve the resumed interrupts through the trust layer's approval desk
    (``trust.approvals.ApprovalService``) and return ``adaptive_approval_decision``
    events (``approval_id``, ``decision``, ``state``, ``tool``, ``waiting_for``,
    ``reason``).

    The client only says yes or no. WHO decides is the host's: ``by`` and ``tenant``
    come from the authenticated request, never from the resume entry. The approval is
    the stored record bound to ONE content hash; an entry that echoes a hash must match
    it. The desk's own rules apply unchanged: the agent identity and the tool's author
    can not approve, a write needs a second distinct approver (``decision: "waiting"``),
    an expired or settled approval is refused, and a denial (also ``cancelled`` or a
    non-boolean answer) denies. A refusal never approves."""
    from control_plane.agent.adaptive.domain.errors import AdaptiveError

    out: list[dict[str, Any]] = []
    for item in resume_decisions(resume):
        ident = item["approval_id"]
        event: dict[str, Any] = {
            "event_type": "adaptive_approval_decision",
            "approval_id": ident,
        }
        try:
            record = await desk.describe(tenant, ident)
            echoed = item.get("hash")
            if echoed is not None and echoed != record.hash:
                raise ValueError(
                    "the approval is bound to a different content hash than the one "
                    "shown"
                )
            view = await desk.resolve(
                ident,
                approve=item["approved"],
                by=by,
                tenant=tenant,
                aliases=aliases,
                reason="" if item["approved"] else f"resume: {item.get('status')}",
            )
        except (AdaptiveError, ValueError) as error:
            event.update(decision="refused", reason=str(error)[:300])
        else:
            state = str(view.get("state"))
            event.update(
                decision=(
                    "approved"
                    if state == "approved"
                    else "denied"
                    if state == "denied"
                    else "waiting"
                ),
                state=state,
                tool={
                    "name": view.get("tool"),
                    "version": view.get("version"),
                    "hash": view.get("hash"),
                },
                waiting_for=list(view.get("waiting_for") or []),
            )
        out.append(event)
    return out


class AguiEncoder:
    """Stateful per run: brackets text and reasoning messages, keeps the adaptive
    state (tools, artifacts) as one snapshot then JSON Patch deltas, and ends the run
    with success, an error or an interrupt."""

    def __init__(
        self,
        thread_id: Optional[str],
        run_id: Optional[str],
        *,
        state: Optional[Mapping[str, Any]] = None,
        messages: Optional[Sequence[Mapping[str, Any]]] = None,
        artifacts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.thread_id = thread_id or ""
        self.run_id = run_id or ""
        self._initial_state = dict(state) if isinstance(state, Mapping) else None
        self._history = [dict(m) for m in messages or ()]
        self._text_id: Optional[str] = None
        self._text = ""
        self._reasoning_id: Optional[str] = None
        self._n = 0
        self._started = False
        self._done = False
        self._seen_calls: set[str] = set()
        self._tools: dict[str, Any] = {}
        #: artifacts already shown in this conversation (earlier runs): the state
        #: namespace is re-created per run, so it must start from them
        self._artifacts: dict[str, Any] = {
            str(k): {kk: vv for kk, vv in v.items() if kk not in _META and kk != "a2ui"}
            for k, v in (artifacts or {}).items()
        }
        self._announced = False
        self._ops: dict[str, list[dict[str, Any]]] = {}
        #: surfaces whose activity the client already holds (later changes are deltas)
        self._shown: set[str] = set()
        self._rejections: dict[str, Any] = {}
        #: the open step (one per model round) and whether its tools have answered
        self._step: Optional[str] = None
        self._step_answered = False
        self._rounds = 0
        #: tool calls whose arguments are streaming: id -> name
        self._streaming: dict[str, str] = {}
        self._interrupts: list[dict[str, Any]] = []

    def _ev(self, kind: str, **body: Any) -> dict[str, Any]:
        return {"type": kind, "timestamp": _now(), **body}

    def _mid(self, prefix: str) -> str:
        self._n += 1
        return f"{self.run_id}-{prefix}{self._n}"

    def start(self) -> list[dict[str, Any]]:
        if self._started:
            return []
        self._started = True
        return [self._ev("RUN_STARTED", threadId=self.thread_id, runId=self.run_id)]

    def _close(self) -> list[dict[str, Any]]:
        out = []
        if self._text_id:
            out.append(self._ev("TEXT_MESSAGE_END", messageId=self._text_id))
            self._history.append(
                {"id": self._text_id, "role": "assistant", "content": self._text}
            )
            self._text_id, self._text = None, ""
        if self._reasoning_id:
            out.append(self._ev("REASONING_MESSAGE_END", messageId=self._reasoning_id))
            out.append(self._ev("REASONING_END", messageId=self._reasoning_id))
            self._reasoning_id = None
        return out

    def _state(self) -> dict[str, Any]:
        return {
            "tools": dict(self._tools),
            "artifacts": dict(self._artifacts),
            "rejections": dict(self._rejections),
        }

    def _delta(self, *ops: dict[str, Any]) -> list[dict[str, Any]]:
        """State events for ``ops``: the first one creates the ``/adaptive`` namespace
        (a snapshot when the client's own state was given, else a patch that leaves its
        other keys alone)."""
        if not ops:
            return []
        if self._announced:
            return [self._ev("STATE_DELTA", delta=list(ops))]
        self._announced = True
        if self._initial_state is not None:
            return [self._ev("STATE_SNAPSHOT", snapshot=self._full_state())]
        return [
            self._ev(
                "STATE_DELTA",
                delta=[
                    {"op": "add", "path": pointer(STATE_KEY), "value": self._state()}
                ],
            )
        ]

    def _full_state(self) -> dict[str, Any]:
        return {**(self._initial_state or {}), STATE_KEY: self._state()}

    def finish(self, error: Optional[str] = None) -> list[dict[str, Any]]:
        if self._done:
            return []
        self._done = True
        out = self.start() + self._close() + self._end_step()
        if error:
            out.append(self._ev("RUN_ERROR", message=error))
        elif self._interrupts:
            out += self._interrupt_events()
        else:
            out.append(
                self._ev(
                    "RUN_FINISHED",
                    threadId=self.thread_id,
                    runId=self.run_id,
                    outcome={"type": "success"},
                )
            )
        return out

    # ------------------------------------------------------------ steps

    def _begin_step(self) -> list[dict[str, Any]]:
        """One step per model round: it opens with the round's first model output
        and closes when the next round's output begins (its tool calls have answered)
        or the run ends."""
        out: list[dict[str, Any]] = []
        if self._step is not None and self._step_answered:
            out += self._end_step()
        if self._step is None:
            self._rounds += 1
            self._step, self._step_answered = f"round-{self._rounds}", False
            out.append(self._ev("STEP_STARTED", stepName=self._step))
        return out

    def _end_step(self) -> list[dict[str, Any]]:
        if self._step is None:
            return []
        name, self._step = self._step, None
        return [self._ev("STEP_FINISHED", stepName=name)]

    # ------------------------------------------------------------ per event

    def encode(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        if self._done:
            return []
        out = self.start()
        kind = event.get("event_type")
        if kind == "content_delta":
            out += self._begin_step() + self._content(event)
        elif kind in ("reasoning_start", "reasoning_delta"):
            out += self._begin_step() + self._reasoning_events(event, kind)
        elif kind == "tool_call_args":
            out += self._begin_step() + self._close() + self._args_delta(event)
        elif kind == "tool_call":
            out += self._begin_step() + self._close() + self._tool_call(event)
        elif kind == "tool_result":
            out += self._close() + self._tool_result(event)
            self._step_answered = self._step is not None
        elif kind == "adaptive_approval_decision":
            out += self._close() + self._decision(event)
        elif kind == "ui_artifact":
            out += self._close() + self._artifact(event)
        elif kind == "adaptive_tool":
            out += self._close() + self._tool_event(event)
        elif kind == "adaptive_catalog":
            out += self._close() + self._catalog(event)
        elif kind == "adaptive_approval_request":
            out += self._close() + self._interrupt(event)
        return out

    def _content(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        delta = _text(event)
        if not delta:
            return []
        out = self._close() if self._reasoning_id else []
        if self._text_id is None:
            self._text_id = self._mid("m")
            out.append(
                self._ev(
                    "TEXT_MESSAGE_START", messageId=self._text_id, role="assistant"
                )
            )
        self._text += delta
        out.append(
            self._ev("TEXT_MESSAGE_CONTENT", messageId=self._text_id, delta=delta)
        )
        return out

    def _reasoning_events(
        self, event: Mapping[str, Any], kind: str
    ) -> list[dict[str, Any]]:
        delta = _reasoning(event) if kind == "reasoning_delta" else ""
        out = self._close() if self._text_id else []
        if self._reasoning_id is None:
            self._reasoning_id = self._mid("r")
            out.append(self._ev("REASONING_START", messageId=self._reasoning_id))
            out.append(
                self._ev(
                    "REASONING_MESSAGE_START",
                    messageId=self._reasoning_id,
                    role="reasoning",
                )
            )
        if delta:
            out.append(
                self._ev(
                    "REASONING_MESSAGE_CONTENT",
                    messageId=self._reasoning_id,
                    delta=delta,
                )
            )
        return out

    def _tool_call(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        out = []
        calls = []
        for call_id, name, args in _calls(event):
            if call_id in self._streaming:
                # its arguments streamed already: the complete call only ends it
                del self._streaming[call_id]
                out.append(self._ev("TOOL_CALL_END", toolCallId=call_id))
            elif call_id in self._seen_calls:
                continue
            else:
                out.append(
                    self._ev("TOOL_CALL_START", toolCallId=call_id, toolCallName=name)
                )
                out.append(self._ev("TOOL_CALL_ARGS", toolCallId=call_id, delta=args))
                out.append(self._ev("TOOL_CALL_END", toolCallId=call_id))
            self._seen_calls.add(call_id)
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        if calls:
            self._history.append(
                {"id": self._mid("c"), "role": "assistant", "toolCalls": calls}
            )
        return out

    def _args_delta(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Token-level argument streaming: ``{event_type: "tool_call_args",
        tool_call_id, name?, delta}`` from a producer that streams a call before it is
        complete. The first one opens the call (``TOOL_CALL_START``), each is one
        ``TOOL_CALL_ARGS``; the complete ``tool_call`` event ends it."""
        call_id = str(event.get("tool_call_id") or "")
        delta = event.get("delta")
        if not call_id or not isinstance(delta, str) or call_id in self._seen_calls:
            return []
        out = []
        if call_id not in self._streaming:
            name = str(event.get("name") or "")
            if not name:
                return []
            self._streaming[call_id] = name
            out.append(
                self._ev("TOOL_CALL_START", toolCallId=call_id, toolCallName=name)
            )
        if delta:
            out.append(self._ev("TOOL_CALL_ARGS", toolCallId=call_id, delta=delta))
        return out

    def _tool_result(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        data = (event.get("message") or {}).get("data") or {}
        content = data.get("content")
        text = content if isinstance(content, str) else json.dumps(content)
        call_id = str(data.get("tool_call_id", ""))
        message_id = self._mid("t")
        self._history.append(
            {"id": message_id, "role": "tool", "content": text, "toolCallId": call_id}
        )
        return [
            self._ev(
                "TOOL_CALL_RESULT",
                messageId=message_id,
                toolCallId=call_id,
                content=text,
                role="tool",
            )
        ]

    def _tool_event(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        tool = event.get("tool")
        if event.get("outcome") == "rejected":
            return self._rejection(event)
        if event.get("outcome") != "ok" or not isinstance(tool, Mapping):
            return []
        name = str(tool.get("name"))
        cleared: list[dict[str, Any]] = []
        if self._rejections.pop(name, None) is not None:
            cleared.append(
                {"op": "remove", "path": pointer(STATE_KEY, "rejections", name)}
            )
        if event.get("op") == "delete":
            if name not in self._tools:
                return self._delta(*cleared)
            del self._tools[name]
            return self._delta(
                *cleared, {"op": "remove", "path": pointer(STATE_KEY, "tools", name)}
            )
        if event.get("op") in ("read", "list", "test"):
            return self._delta(*cleared)
        row = {k: v for k, v in tool.items() if k != "hash"}
        self._tools[name] = row
        return self._delta(
            *cleared,
            {"op": "add", "path": pointer(STATE_KEY, "tools", name), "value": row},
        )

    def _rejection(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        """AG-UI has no event for a refused operation (the refusal itself is the tool
        result). What a UI can show, the operation and the reason, is state:
        ``/adaptive/rejections/<tool>`` (``_`` when no tool is named), replaced by the
        next refusal and removed when that tool's operation succeeds."""
        tool = event.get("tool")
        name = str(tool.get("name")) if isinstance(tool, Mapping) else "_"
        row = {"op": event.get("op"), "reason": event.get("reason")}
        self._rejections[name] = row
        return self._delta(
            {"op": "add", "path": pointer(STATE_KEY, "rejections", name), "value": row}
        )

    def _catalog(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        self._tools = {
            str(t["name"]): dict(t)
            for t in event.get("tools") or []
            if isinstance(t, Mapping) and t.get("name")
        }
        return self._delta(
            {
                "op": "add",
                "path": pointer(STATE_KEY, "tools"),
                "value": dict(self._tools),
            }
        )

    def _artifact(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        body = {k: v for k, v in event.items() if k not in _META}
        ident = str(event.get("artifact_id"))
        a2ui = body.pop("a2ui", None)
        retired = body.get("mutates")
        ops = []
        if isinstance(retired, str) and retired != ident and retired in self._artifacts:
            del self._artifacts[retired]
            ops.append(
                {"op": "remove", "path": pointer(STATE_KEY, "artifacts", retired)}
            )
        self._artifacts[ident] = body
        ops.append(
            {"op": "add", "path": pointer(STATE_KEY, "artifacts", ident), "value": body}
        )
        out = self._delta(*ops)
        if isinstance(a2ui, list) and a2ui:
            out.append(self._a2ui_activity(ident, a2ui))
        if body.get("kind") == "mcp_app":
            out.append(self._mcp_activity(ident, body))
        return out

    def _a2ui_activity(
        self, ident: str, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """The activity replays on its own in a fresh renderer, so it carries every
        operation since the surface was last created."""
        ops = self._ops.setdefault(ident, [])
        reset = ident not in self._shown
        added = []
        for message in messages:
            if "deleteSurface" in message:
                ops.clear()
                added.clear()
                reset = True
            else:
                ops.append(message)
                added.append(message)
        message_id = f"{A2UI_ACTIVITY}-{ident}"
        if reset:
            self._shown.add(ident)
            return self._ev(
                "ACTIVITY_SNAPSHOT",
                messageId=message_id,
                activityType=A2UI_ACTIVITY,
                content={"a2ui_operations": list(ops)},
                replace=True,
            )
        # the client holds the activity: only the new operations are appended
        # (RFC 6902 ``-`` is the end of the array)
        return self._ev(
            "ACTIVITY_DELTA",
            messageId=message_id,
            activityType=A2UI_ACTIVITY,
            patch=[
                {"op": "add", "path": "/a2ui_operations/-", "value": m} for m in added
            ],
        )

    def _mcp_activity(self, ident: str, body: Mapping[str, Any]) -> dict[str, Any]:
        digest = hashlib.sha256(
            f"{SERVER_ID}:{ident}:{body.get('version')}".encode()
        ).hexdigest()[:16]
        return self._ev(
            "ACTIVITY_SNAPSHOT",
            messageId=f"{MCP_APPS_ACTIVITY}-{ident}",
            activityType=MCP_APPS_ACTIVITY,
            content={
                "resourceUri": resource_uri(ident),
                "serverId": SERVER_ID,
                "serverHash": digest,
                "toolInput": {},
                "result": {"content": []},
            },
            replace=True,
        )

    def _interrupt(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        """An approval request does not cut the run: the model goes on (it can tell the
        user the tool waits) and the run ENDS with the interrupts collected, so a
        resume starts the next run (``finish``)."""
        approval = str(event.get("approval_id") or self._mid("a"))
        tool = event.get("tool") if isinstance(event.get("tool"), Mapping) else {}
        interrupt: dict[str, Any] = {
            "id": approval,
            "reason": INTERRUPT_REASON,
            "message": str(event.get("summary") or "Approve this tool?"),
            "responseSchema": {
                "type": "object",
                "properties": {
                    "approved": {"type": "boolean"},
                    # optional echo of the content hash the person was shown: when
                    # given it must equal the one the approval is bound to
                    "hash": {"type": "string"},
                },
                "required": ["approved"],
                "additionalProperties": False,
            },
            "metadata": {
                "tool": event.get("tool"),
                "hash": tool.get("hash", ""),
                "capabilities": event.get("capabilities") or [],
            },
        }
        expires = iso(event.get("expires_at"))
        if expires:
            interrupt["expiresAt"] = expires
        if all(i["id"] != approval for i in self._interrupts):
            self._interrupts.append(interrupt)
        return []

    def _interrupt_events(self) -> list[dict[str, Any]]:
        return [
            # the state a resume needs travels before the interrupting RUN_FINISHED
            self._ev("STATE_SNAPSHOT", snapshot=self._full_state()),
            self._ev("MESSAGES_SNAPSHOT", messages=list(self._history)),
            self._ev(
                "RUN_FINISHED",
                threadId=self.thread_id,
                runId=self.run_id,
                outcome={"type": "interrupt", "interrupts": list(self._interrupts)},
            ),
        ]

    def _decision(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        """What the trust layer did with a resumed approval (``apply_resume``), as the
        ``adaptive-approval`` activity: ``decision`` is approved, denied, waiting (a
        second approver is needed) or refused (``reason``)."""
        ident = str(event.get("approval_id") or "")
        if not ident:
            return []
        content = {
            k: event[k]
            for k in (
                "approval_id",
                "decision",
                "state",
                "tool",
                "waiting_for",
                "reason",
            )
            if event.get(k) not in (None, "", [])
        }
        return [
            self._ev(
                "ACTIVITY_SNAPSHOT",
                messageId=f"{APPROVAL_ACTIVITY}-{ident}",
                activityType=APPROVAL_ACTIVITY,
                content=content,
                replace=True,
            )
        ]


def envelope(agui_event: Mapping[str, Any]) -> dict[str, Any]:
    """How the runtime carries an AG-UI event on the native stream."""
    return {
        "event_type": "agui",
        "timestamp": agui_event.get("timestamp", _now()),
        "agui": dict(agui_event),
    }


__all__ = [
    "A2UI_ACTIVITY",
    "APPROVAL_ACTIVITY",
    "A2uiTap",
    "AguiEncoder",
    "INTERRUPT_REASON",
    "MCP_APPS_ACTIVITY",
    "STATE_KEY",
    "WireOptions",
    "apply_resume",
    "envelope",
    "resume_decisions",
]
