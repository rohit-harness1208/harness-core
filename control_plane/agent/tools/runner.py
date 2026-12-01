"""Run the model's tool calls: inject -> run -> result card.

Copied from ``libs/workflow/agent.py`` (the body of ``HarnessAgent._tool_node``
and ``_count_document_tool_details``). Changes: the per-tool-name argument
chain is gone; each tool's declared needs are filled by the injector
(``agent.tools.injector``) with the same values, and a tool's ``requires``
replace the ``python_executor`` "no rep" gate (same message, same warning).
Document-source numbering follows the tools' ``document_source`` flag (the
session's and the rest of the client's, ``AgentContext.document_sources``)
instead of a fixed name list. Timing lines go through the caller's
``log_timing`` (the runtime's, same text).
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from langchain_core.messages import ToolMessage
from libs.logging.logging import get_logger

from control_plane.agent.tools.base import BaseTool
from control_plane.agent.tools.injector import ToolInjector, chat_values

logger = get_logger(__name__)

LogTiming = Callable[..., None]


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def count_document_tool_details(messages: list, document_tools: Iterable[str]) -> int:
    """Count prior document-style tool results for source_id numbering."""
    names = set(document_tools)
    document_count = 0

    for message in messages:
        try:
            message_type = getattr(message, "type", None) or (
                message.get("type") if isinstance(message, dict) else None
            )
            message_name = getattr(message, "name", None) or (
                message.get("name") if isinstance(message, dict) else None
            )
            if message_type != "tool" or message_name not in names:
                continue

            additional_kwargs = getattr(message, "additional_kwargs", None) or (
                message.get("additional_kwargs") if isinstance(message, dict) else None
            )
            tool_details = (
                additional_kwargs.get("tool_details")
                if isinstance(additional_kwargs, dict)
                else None
            )
            if isinstance(tool_details, list):
                document_count += len(tool_details)
        except Exception as e:
            logger.warning(f"Error counting document tool details: {e}")
            continue

    return document_count


def result_kwargs(extra_kwargs: dict, run_id: Optional[str]) -> dict:
    """A tool result's ``additional_kwargs``: its own, stamped with the run,
    a message id and a timestamp unless it carries them."""
    additional_kwargs = extra_kwargs.copy()
    existing_run_id = additional_kwargs.get("runId") or additional_kwargs.get("run_id")
    if not existing_run_id and run_id:
        additional_kwargs["run_id"] = run_id
    if "message_id" not in additional_kwargs:
        additional_kwargs["message_id"] = str(uuid.uuid4())
    additional_kwargs.setdefault("timestamp", _now_ms())
    return additional_kwargs


def _no_timing(*args: Any, **kwargs: Any) -> None:
    return None


class ToolRunner:
    """Runs one model turn's tool calls for a chat session."""

    def __init__(self, injector: Optional[ToolInjector] = None) -> None:
        self.injector = injector or ToolInjector()

    async def run_calls(
        self,
        tool_calls: list,
        messages: list,
        context: Any,
        tools_by_name: dict[str, BaseTool],
        log_timing: LogTiming = _no_timing,
    ) -> list[ToolMessage]:
        """One ``ToolMessage`` per call, in order (the old tool node)."""
        outputs = []
        document_tools = {
            name for name, tool in tools_by_name.items() if tool.document_source
        } | set(getattr(context, "document_sources", ()) or ())
        next_document_source_id = count_document_tool_details(messages, document_tools)
        values = chat_values(context, conversation=messages)
        for tool_call in tool_calls:
            tool_start = time.perf_counter()
            tool_name = tool_call["name"]
            tool = tools_by_name[tool_name]

            refusal = self.injector.refusal(tool, values)
            if refusal is not None:
                logger.warning(
                    f"Blocked {tool_name} for user {context.user_id}: "
                    "no provider_user_id"
                )
                outputs.append(
                    ToolMessage(
                        content=refusal,
                        name=tool_name,
                        tool_call_id=tool_call["id"],
                        additional_kwargs={"run_id": context.run_id},
                    )
                )
                continue

            tool_args = self.injector.fill(tool, tool_call["args"], values)
            if tool.document_source:
                tool_args["start_source_id"] = next_document_source_id

            tool_result = await tool.run(tool_args)
            log_timing(
                "tool_ainvoke",
                tool_start,
                tool_name=tool_name,
                size=(
                    len(str(tool_result.get("context", "")))
                    if isinstance(tool_result, dict)
                    else None
                ),
            )
            logger.debug(f"--------- Invoked tool {tool_name}")

            additional_kwargs = result_kwargs(
                tool_result["extra_kwargs"], context.run_id
            )

            tool_details = additional_kwargs.get("tool_details")
            if tool.document_source and isinstance(tool_details, list):
                next_document_source_id += len(tool_details)

            outputs.append(
                ToolMessage(
                    content=tool_result["context"],
                    name=tool_name,
                    tool_call_id=tool_call["id"],
                    additional_kwargs=additional_kwargs,
                )
            )
        return outputs


__all__ = ["ToolRunner", "count_document_tool_details", "result_kwargs"]
