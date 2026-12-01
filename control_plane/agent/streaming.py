"""LangGraph message chunks -> the frontend's stream events.

Copied from ``libs/workflow/agent.py``: ``HarnessAgent._classify_chunk`` and
``_format_stream_event`` (now ``StreamFormatter``, which keeps the reasoning
block id between chunks as the agent did), ``reasoning_summary_text``, and the
post-run card events the agent emitted from this run's tool messages
(``chart_data``, ``html_card``, ``map_card``, ``target_list``, ``table_data``;
the scans in ``run_with_streaming`` and the ``_*_card_events`` helpers).
Unchanged, except that the card scans are functions of the run's new messages.
"""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import messages_to_dict
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class StreamFormatter:
    """Formats one run's message chunks as stream events."""

    def __init__(self, run_id: Optional[str]) -> None:
        self.run_id = run_id
        self._current_reasoning_id: Optional[str] = None

    def classify(self, message_chunk):
        """Determine event type and accumulation strategy"""
        message_type = type(message_chunk).__name__

        # Handle ToolMessage
        if message_type == "ToolMessage":
            return "tool_result", None, True

        # Handle HumanMessage
        if message_type == "HumanMessage":
            return "human_message", None, True

        # Handle AI messages
        if "AIMessage" in message_type:
            content = message_chunk.content

            # Check for complete tool calls (not streaming arguments)
            if hasattr(message_chunk, "tool_calls") and message_chunk.tool_calls:
                # Only emit if we have a complete tool call with arguments
                tool_call = message_chunk.tool_calls[0]
                if (
                    tool_call.get("name")
                    and tool_call.get("args")
                    and tool_call.get("id")
                ):
                    return "tool_call", None, True
                else:
                    # Skip incomplete tool call chunks
                    return None, None, False

            # Check if content is a list (complex content with reasoning/function calls)
            if isinstance(content, list) and len(content) > 0:
                first_item = content[0]

                if isinstance(first_item, dict):
                    content_type = first_item.get("type")

                    # Reasoning content
                    if content_type == "reasoning":
                        reasoning_id = first_item.get("id")
                        # Check if reasoning has content (not just empty)
                        summary = first_item.get("summary", [])
                        if summary and len(summary) > 0:
                            # Use the ID from content, or fall back to stored ID
                            if not reasoning_id:
                                reasoning_id = self._current_reasoning_id
                            else:
                                # Store the ID for future chunks
                                self._current_reasoning_id = reasoning_id
                            return "reasoning_delta", reasoning_id, False

                        # Reasoning start - store the ID
                        if reasoning_id:
                            self._current_reasoning_id = reasoning_id
                        return "reasoning_start", reasoning_id, False

                    # Function call in content (for backward compatibility)
                    elif content_type == "function_call":
                        # Check if it has complete arguments
                        if first_item.get("name") and first_item.get("arguments"):
                            return "tool_call", None, True
                        # Skip incomplete function call chunks
                        return None, None, False

                    # Text content in list format
                    elif content_type == "text":
                        return "content_delta", "response_content", False

            # Simple string content (actual response text)
            elif isinstance(content, str) and content:
                return "content_delta", "response_content", False

            # Empty content (start of message)
            elif content == "" or (isinstance(content, list) and len(content) == 0):
                return "message_start", None, False

        # Default
        return "message_delta", None, False

    def format(self, message_chunk):
        """Format a message chunk into a structured streaming event"""
        event_type, accumulation_key, is_complete = self.classify(message_chunk)

        # Skip events that should not be emitted (like incomplete tool calls)
        if event_type is None:
            return None

        # Convert message to dict (same format as storage)
        message_dict = messages_to_dict([message_chunk])[0]

        # Build event
        event = {
            "event_type": event_type,
            "timestamp": _now_ms(),
            "message": message_dict,
            "is_complete": is_complete,
            "run_id": self.run_id,
        }

        if "data" in message_dict and "additional_kwargs" in message_dict["data"]:
            raw_id = message_dict["data"].get("id", "")
            # AzureChatOpenAI chunks carry a lc_run- internal ID — use UUID instead
            msg_id = (
                raw_id
                if raw_id and not raw_id.startswith("lc_run-")
                else str(uuid.uuid4())
            )
            message_dict["data"]["additional_kwargs"].update(
                {"message_id": msg_id, "run_id": self.run_id}
            )
            # Backfill response_metadata["id"] for frontend consistency
            resp_meta = message_dict["data"].get("response_metadata")
            if isinstance(resp_meta, dict) and "id" not in resp_meta:
                resp_meta["id"] = msg_id

        # Normalize content to array format for frontend consistency.
        # AzureChatOpenAI streams content as a plain string; ChatOpenAI uses a list.
        data = message_dict.get("data", {})
        content = data.get("content")
        if isinstance(content, str) and content:
            data["content"] = [{"type": "text", "text": content, "index": 0}]

        # Add accumulation key for incremental content
        if accumulation_key:
            event["accumulation_key"] = accumulation_key

        return event


def reasoning_summary_text(event: dict) -> str:
    """Return the reasoning-summary text a ``reasoning_delta`` event will render.

    Reads the same place the frontend does — ``message.data.content[0].summary``,
    joining the ``text`` of each summary part — so anything measuring reasoning
    output cannot drift from what actually reaches the UI.

    Returns ``""`` for the block-open delta, which carries a summary part with
    empty text before any token has arrived.
    """
    content = (event.get("message") or {}).get("data", {}).get("content")
    if not isinstance(content, list) or not content:
        return ""
    first = content[0]
    if not isinstance(first, dict):
        return ""
    summary = first.get("summary")
    if not isinstance(summary, list):
        return ""
    return "".join(part.get("text", "") for part in summary if isinstance(part, dict))


def _tool_kwargs(msg: dict) -> dict:
    return msg.get("data", {}).get("additional_kwargs", {})


def chart_data_events(new_messages_dict, session_id, run_id):
    """One ``chart_data`` event per tool message of this run that carries one.

    Restricted to tool messages produced in THIS run: the state is the full
    conversation history, so scanning all of it re-emits prior turns' charts
    (re-stamped with the current run_id), which the frontend cannot dedupe by
    run_id and renders as a duplicate chart on follow-up turns.
    """
    events = []
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            chart_data = _tool_kwargs(msg).get("chart_data")
            if chart_data:
                events.append(
                    {
                        "event_type": "chart_data",
                        "timestamp": _now_ms(),
                        "session_id": session_id,
                        "run_id": run_id,
                        "chart_data": chart_data,
                    }
                )
    return events


def html_card_events(new_messages_dict, session_id, run_id):
    """One ``html_card`` event per tool message of this run that carries one
    (same this-run-only scoping as the chart events)."""
    events = []
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            html_card = _tool_kwargs(msg).get("html_card")
            if html_card:
                logger.info(
                    f"[html_card] Emitting html_card event ({len(html_card)} chars)"
                )
                events.append(
                    {
                        "event_type": "html_card",
                        "timestamp": _now_ms(),
                        "session_id": session_id,
                        "run_id": run_id,
                        "content": html_card,
                    }
                )
    return events


def map_card_events(new_messages_dict, session_id, run_id):
    """Build the ``map_card`` SSE event for this run's tool messages.

    One card per turn: if several tool messages in the run each carry an
    ``additional_kwargs.map_card`` (e.g. a territory lookup followed by a
    route), only the **last** one is emitted — the most recent / most specific
    card wins, so a single question never renders two map cards.
    ``new_messages_dict`` MUST be the this-run-only slice
    (``messages_dict[len(all_messages):]``); the caller is responsible for that
    scoping so prior-run cards are not re-emitted.
    """
    latest = None
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            card = _tool_kwargs(msg).get("map_card")
            if card:
                latest = card
    if latest is None:
        return []
    return [
        {
            "event_type": "map_card",
            "timestamp": _now_ms(),
            "session_id": session_id,
            "run_id": run_id,
            "map_card": latest,
        }
    ]


def target_list_card_events(new_messages_dict, session_id, run_id):
    """Build the ``target_list`` SSE event for this run's tool messages.

    One card per turn: if several tool messages in the run each carry an
    ``additional_kwargs.target_list_card`` (e.g. build then save), only the
    **last** one is emitted — the most recent / most specific card wins, so a
    single question never renders two target-list cards. Mirrors
    ``map_card_events``: ``new_messages_dict`` MUST be the this-run-only slice.
    """
    latest = None
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            card = _tool_kwargs(msg).get("target_list_card")
            if card:
                latest = card
    if latest is None:
        return []
    return [
        {
            "event_type": "target_list",
            "timestamp": _now_ms(),
            "session_id": session_id,
            "run_id": run_id,
            "target_list": latest,
        }
    ]


def table_card_events(new_messages_dict, session_id, run_id):
    """Build the ``table_data`` SSE events for this run's tool messages.

    ``render_table`` returns its grid in ``additional_kwargs.table_data``. The
    voice path forwards it to LiveKit; chat has to emit it as a dedicated event
    or the frontend never draws the card.

    Unlike ``map_card_events`` this emits EVERY distinct table, in order: one
    question can legitimately ask for two lists, and the card is cheap. An
    identical payload (the model re-calling the tool with the same rows) is
    emitted once. ``new_messages_dict`` MUST be the this-run-only slice, as for
    the other card helpers.
    """
    events = []
    seen = []
    for msg in new_messages_dict:
        if msg.get("type") != "tool":
            continue
        table = _tool_kwargs(msg).get("table_data")
        if not isinstance(table, dict) or not table or table in seen:
            continue
        seen.append(table)
        events.append(
            {
                "event_type": "table_data",
                "timestamp": _now_ms(),
                "session_id": session_id,
                "run_id": run_id,
                # Copied: the event goes to the bus while the original is persisted
                # in the tool message, and neither may be able to rewrite the other.
                "table_data": copy.deepcopy(table),
            }
        )
    return events


def card_events(new_messages_dict, session_id, run_id) -> list[dict[str, Any]]:
    """Every post-run card event of this run, in the old order: charts, html
    cards, the map card, the target-list card, then the tables."""
    return [
        *chart_data_events(new_messages_dict, session_id, run_id),
        *html_card_events(new_messages_dict, session_id, run_id),
        *map_card_events(new_messages_dict, session_id, run_id),
        *target_list_card_events(new_messages_dict, session_id, run_id),
        *table_card_events(new_messages_dict, session_id, run_id),
    ]


__all__ = [
    "StreamFormatter",
    "card_events",
    "chart_data_events",
    "html_card_events",
    "map_card_events",
    "reasoning_summary_text",
    "table_card_events",
    "target_list_card_events",
]
