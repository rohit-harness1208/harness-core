"""The read-only ``skill`` tool, and the wrapper that records other tools'
calls so the learner can see them."""

from __future__ import annotations

import json
from typing import Any

from control_plane.agent.adaptive.domain.events import ToolCall, ToolResult
from control_plane.agent.adaptive.learning.layer import SkillLayer, handle_skill_op
from control_plane.agent.adaptive.recorder import Recorder
from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.spec import ToolSpec

SKILL_NAME = "skill"
SKILL_DESCRIPTION = (
    "Look up skills: written knowledge about how to do things here (procedures, "
    "parameter conventions, shortcuts learned from earlier work). ops: search "
    "(query -> matching skills with descriptions), read (name -> the skill; long "
    "ones show an outline, then load only the sections you need with sections=[ids]). "
    "Read-only."
)
SKILL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["search", "read"]},
        "query": {"type": "string", "description": "search: what you need to do"},
        "k": {"type": "integer", "description": "search: how many results (default 5)"},
        "name": {"type": "string", "description": "read: the skill's name"},
        "sections": {
            "type": "array",
            "items": {"type": "string"},
            "description": "read: section ids to load (from the outline); ['*'] for all",
        },
    },
    "required": ["op"],
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


class SkillTool(BaseTool):
    name = SKILL_NAME

    def __init__(self, layer: SkillLayer) -> None:
        self.layer = layer
        self.spec = ToolSpec(SKILL_NAME, SKILL_DESCRIPTION, args_schema=SKILL_SCHEMA)

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        result = await handle_skill_op(self.layer, args)
        return {
            "context": _json(result),
            "extra_kwargs": {
                "adaptive": {"op": result.get("op"), "ok": result.get("ok")}
            },
        }


class TracedTool(BaseTool):
    """Records a tool's call (before it runs) and result (after) in the run
    log with capped arguments and output, then delegates. Wraps the session's
    own tools and the ``tool`` meta-tool, which are otherwise not in the log;
    created tools record themselves. Same name, spec, needs: transparent to the
    model and the injector."""

    def __init__(self, inner: BaseTool, recorder: Recorder, *, op_class: str = "read"):
        self.inner = inner
        self.recorder = recorder
        self.op_class = op_class
        self.name = inner.name
        self.spec = inner.spec
        self.needs = inner.needs
        self.voice_needs = inner.voice_needs
        self.requires = inner.requires
        self.document_source = inner.document_source

    def voice_arguments(self, arguments: dict, metadata: dict) -> dict:
        return self.inner.voice_arguments(arguments, metadata)

    def needs_for(self, channel: str):
        return self.inner.needs_for(channel)

    def as_langchain(self) -> Any:
        return self.inner.as_langchain()

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        rec = self.recorder
        model_args = {k: v for k, v in args.items() if not str(k).startswith("_ctx_")}
        call_id = rec.ids.new_id()
        try:
            await rec.intend(
                ToolCall(
                    call_id=call_id,
                    tool=self.name,
                    op_class=self.op_class,
                    args=rec.cap_args(model_args),
                )
            )
        except Exception:
            return {
                "context": _json(
                    {
                        "ok": False,
                        "error": {
                            "code": "not_recorded",
                            "message": "the call could not be recorded, so it was not run",
                        },
                    }
                ),
                "extra_kwargs": {},
            }
        try:
            result = await self.inner.run(args, config)
        except BaseException as error:
            await rec.record(
                ToolResult(
                    call_id=call_id,
                    ok=False,
                    summary=f"{type(error).__name__}"[:200],
                    error_kind="raised",
                )
            )
            raise
        context = result.get("context") if isinstance(result, dict) else str(result)
        await rec.record(
            ToolResult(
                call_id=call_id,
                ok=_looks_ok(context),
                summary=str(context)[:200],
                output=rec.cap_text(str(context)),
                chars=len(str(context)),
            )
        )
        return result


def _looks_ok(context: Any) -> bool:
    """A tool result is a failure when it is the harness's error envelope
    (``{"ok": false, ...}``); anything else is a success. Structure only."""
    if isinstance(context, str) and context.startswith("{"):
        try:
            body = json.loads(context)
        except ValueError:
            return True
        return not (isinstance(body, dict) and body.get("ok") is False)
    return True


__all__ = ["SKILL_NAME", "SkillTool", "TracedTool"]
