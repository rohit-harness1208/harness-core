"""Inbound ``ui_action``: a named action of a surface, back from the client.

The client reports *which action fired and with what values*; the host decides
what happens. Identity is never read from the event (the caller passes the
host-derived tenant and user), an action must be declared by the live surface
and wired to a component, and the outcome is only ever:

- a user message (the action's text with the client's scalar values filled in)
  that the host appends as the user's own turn, or
- a call of a created, read-only tool (no risky capability) that the host runs
  through the normal invoker, so every usual check still applies.

Generated UI can never approve anything: events that carry approval or identity
fields are refused outright, ``tool`` (the meta-tool) cannot be a target, and
approvals have their own channel (``adaptive_approval_decision``) that this
module does not touch.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Awaitable, Callable, Mapping, Optional

from control_plane.agent.adaptive.domain.capability import OpClass, Risk, op_class_of
from control_plane.agent.adaptive.domain.declarative import (
    DeclarativeError,
    resolve_action,
)
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.domain.ui_artifact import ArtifactBook
from control_plane.agent.adaptive.ui.declarative import KIND, parse_surface

#: fields a ui_action may never carry (identity and approvals are host-only)
FORBIDDEN_FIELDS = frozenset(
    {
        "tenant_id",
        "user_id",
        "principal",
        "actor",
        "approval_id",
        "approved",
        "approve",
        "decision",
        "token",
        "scope",
    }
)
MAX_CONTEXT_VALUE = 500
MAX_CONTEXT_KEYS = 20


@dataclasses.dataclass(frozen=True)
class UiAction:
    surface_id: str
    action: str
    source_component_id: str = ""
    context: Mapping[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class ActionOutcome:
    ok: bool
    #: ``message`` | ``tool`` | ``refused``
    kind: str
    text: str = ""
    tool: str = ""
    args: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    reason: str = ""

    @classmethod
    def refuse(cls, reason: str) -> ActionOutcome:
        return cls(False, "refused", reason=reason)


def parse_ui_action(event: Mapping[str, Any]) -> UiAction:
    """The ``ui_action`` event body (CONTRACT.md) as an action; raises
    ``DeclarativeError`` for a malformed one."""
    if not isinstance(event, Mapping):
        raise DeclarativeError("ui_action must be an object")
    banned = sorted(FORBIDDEN_FIELDS & set(event))
    if banned:
        raise DeclarativeError(
            f"ui_action may not carry {banned}",
            hint="identity and approvals come from the host, never from the UI",
        )
    surface, action = event.get("surface_id"), event.get("action")
    if not isinstance(surface, str) or not isinstance(action, str):
        raise DeclarativeError("ui_action needs surface_id and action (strings)")
    context = event.get("context") or {}
    if not isinstance(context, Mapping) or len(context) > MAX_CONTEXT_KEYS:
        raise DeclarativeError(
            f"context must be an object of at most {MAX_CONTEXT_KEYS} values"
        )
    scalars = {
        str(k): (v[:MAX_CONTEXT_VALUE] if isinstance(v, str) else v)
        for k, v in context.items()
        if isinstance(v, (str, int, float, bool))
    }
    source = event.get("source_component_id", "")
    return UiAction(surface, action, source if isinstance(source, str) else "", scalars)


def from_a2ui(message: Mapping[str, Any]) -> UiAction:
    """A2UI's client ``action`` message (name, surfaceId, sourceComponentId,
    context) as a ``UiAction``."""
    body = message.get("action", message) if isinstance(message, Mapping) else {}
    if not isinstance(body, Mapping):
        body = {}
    return parse_ui_action(
        {
            "surface_id": body.get("surfaceId"),
            "action": body.get("name"),
            "source_component_id": body.get("sourceComponentId", ""),
            "context": body.get("context") or {},
        }
    )


ToolLookup = Callable[[str], Awaitable[Optional[ToolVersion]]]


class ActionRouter:
    def __init__(self, book: ArtifactBook, tools: ToolLookup) -> None:
        self.book = book
        self.tools = tools

    async def route(
        self, event: Mapping[str, Any], *, tenant_id: str, user_id: str
    ) -> ActionOutcome:
        """What the host should do for ``event``. ``tenant_id``/``user_id`` are
        the host's own (a refusal without them: nothing runs anonymously)."""
        if not tenant_id or not user_id:
            return ActionOutcome.refuse(
                "no identity: a ui_action needs a signed-in user"
            )
        try:
            act = parse_ui_action(event)
        except DeclarativeError as error:
            return ActionOutcome.refuse(f"{error.message} ({error.hint})")
        live = self.book.get(act.surface_id)
        if live is None or live.kind != KIND:
            return ActionOutcome.refuse(f"no live surface {act.surface_id!r}")
        surface = parse_surface(live)
        wired = any(
            body.get("action") == act.action
            for node in surface.get("components", [])
            for body in (node.get("actions") or {}).values()
            if (
                not act.source_component_id or node.get("id") == act.source_component_id
            )
        )
        if not wired:
            return ActionOutcome.refuse(
                f"action {act.action!r} is not wired to "
                f"{act.source_component_id or 'any component'} of this surface"
            )
        try:
            resolved = resolve_action(surface, act.action, act.context)
        except DeclarativeError as error:
            return ActionOutcome.refuse(error.message)
        if resolved.kind == "message":
            return ActionOutcome(True, "message", text=resolved.text)
        version = await self.tools(resolved.tool)
        if version is None:
            return ActionOutcome.refuse(f"no active tool {resolved.tool!r}")
        caps = version.capability_set
        if op_class_of(caps) is not OpClass.READ or any(
            c.risk is Risk.RISKY for c in caps
        ):
            return ActionOutcome.refuse(
                f"tool {resolved.tool!r} is not read-only: a surface cannot trigger it"
            )
        return ActionOutcome(True, "tool", tool=resolved.tool, args=dict(resolved.args))


__all__ = [
    "ActionOutcome",
    "ActionRouter",
    "FORBIDDEN_FIELDS",
    "UiAction",
    "from_a2ui",
    "parse_ui_action",
]
