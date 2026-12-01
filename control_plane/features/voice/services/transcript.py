"""
VAPI transcript extraction and transformation.
Converts raw VAPI webhook data into our internal message format.

Copied from ``processors/vapi_processors/transcript_transformer.py``, unchanged.
The medical-term replacer is still the libs helper (it reaches the client
registry inside; it goes with the registry in phase 10).
"""

import json
import re
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from libs.logging.logging import get_logger
from libs.sentry import capture_exception
from libs.utils.safe_json_parse import safe_parse_json

from control_plane.tenancy import replace_medical_terms

logger = get_logger(__name__)
SYNTHETIC_BOT_MESSAGES = {"workflow execution completed"}

# Renderable card payloads a tool may return in ``extra_kwargs``.
#
# CAUTION this is an ALLOW-LIST, and anything absent from it is silently dropped when a
# VAPI transcript is transformed into our message format - so that card does not come
# back when the rep reloads the session. `render_table` shipped after this list was
# written and its ``table_data`` was never added, which is why maps and wizard charts
# survived a refresh and markdown tables did not.
#
# A new renderable payload MUST be added here as well as to its SSE event in
# libs/workflow/agent.py. test_voice_card_persistence guards that.
RENDERABLE_CARD_KEYS = (
    "chart_data",
    "map_card",
    "target_list_card",
    "table_data",
)


def _now_ms() -> int:
    return int(datetime.now().timestamp() * 1000)


def _entry_time_ms(entry: Dict) -> Optional[int]:
    """The epoch-ms ``time`` VAPI and vox put on every transcript entry, or
    None when it is absent or not a positive number."""
    value = entry.get("time")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value > 0 else None


def _should_skip_transcript_bot_message(content: str) -> bool:
    """Filter non-spoken VAPI status messages from persisted transcripts."""
    normalized_content = " ".join(str(content).split()).strip().lower()
    return normalized_content in SYNTHETIC_BOT_MESSAGES


_TOOL_CALL_TEXT_START = re.compile(r'\{\s*"(?:tool|name)"\s*:')
# Stray non-Latin tokens the model has emitted right after a leaked call blob.
_NON_ASCII_RUN = re.compile(r"[^\x00-\x7f]+")


def _strip_tool_call_text(content: str) -> str:
    """Remove tool calls the model wrote as text instead of calling the tool.

    Seen on post-call openers: ``{"tool":"get_site_info_post_call","arguments":
    {...}}`` followed by the real greeting. Only a JSON object naming a tool
    alongside ``arguments``/``parameters`` is removed, so ordinary speech that
    happens to contain braces is left alone.
    """
    if not isinstance(content, str) or "{" not in content:
        return content
    decoder = json.JSONDecoder()
    parts = []
    pos = 0
    stripped = False
    for match in _TOOL_CALL_TEXT_START.finditer(content):
        start = match.start()
        if start < pos:
            continue
        try:
            obj, end = decoder.raw_decode(content, start)
        except ValueError:
            continue
        if not (
            isinstance(obj, dict)
            and isinstance(obj.get("tool") or obj.get("name"), str)
            and ("arguments" in obj or "parameters" in obj)
        ):
            continue
        parts.append(content[pos:start])
        rest = content[end:].lstrip()
        junk = _NON_ASCII_RUN.match(rest)
        pos = len(content) - len(rest) + (junk.end() if junk else 0)
        stripped = True
    if not stripped:
        return content
    parts.append(content[pos:])
    return " ".join("".join(parts).split())


def extract_prerequisites(webhook_data: Dict, call_id: str) -> Dict:
    """Extract all session/run metadata from the end-of-call webhook payload."""
    try:
        message_data = webhook_data.get("message", {})
        call_data = webhook_data.get("call", {})
        assistant_config = (
            call_data.get("assistant")
            or webhook_data.get("assistant")
            or message_data.get("call", {}).get("assistant")
        )
        if not assistant_config:
            logger.error(f"Missing assistant config in webhook data for call {call_id}")
            raise ValueError("Missing assistant configuration in webhook data")

        recorded_metadata = assistant_config.get("metadata", {})
        artifact = message_data.get("artifact", {})
        s2s_enabled = recorded_metadata.get("s2sEnabled")
        if not isinstance(s2s_enabled, bool):
            # Older calls may lack the snapshot; use their actual assistant
            # blocks instead of consulting today's rollout state.
            s2s_enabled = any(
                isinstance(assistant_config.get(key), dict)
                and assistant_config[key].get("enabled") is True
                for key in ("gptLive", "realtime")
            )

        session_id = recorded_metadata.get("sessionId")
        if not session_id:
            logger.error(f"Missing sessionId in webhook metadata for call {call_id}")
            raise ValueError("Missing sessionId in webhook metadata")

        return {
            "message_data": message_data,
            "s2s_enabled": s2s_enabled,
            "session_id": session_id,
            "user_id": recorded_metadata.get("userId"),
            "run_id": recorded_metadata.get("runId"),
            "session_type": recorded_metadata.get("sessionType", "voice"),
            "transcript": artifact.get("messages", []),
            "raw_transcript": artifact.get("transcript", ""),
            "voice_session_start_time": message_data.get("timestamp"),
            "tam_user_id": recorded_metadata.get("tamUserId"),
            "persona": recorded_metadata.get("persona"),
            "user_email": recorded_metadata.get("userEmail"),
            "duration_seconds": message_data.get("durationSeconds"),
            # Prompt variant routed from post_call_agent_config metadata; used
            # by tenants (e.g. ClientA) to persist the cohort assignment on the
            # session row for compliance dashboard analytics.
            "prompt_variant": recorded_metadata.get("promptVariant"),
            # When post_call_agent_config eagerly resolved the rep's
            # pre-picked HCP/HCO server-side (skipping the live tool call),
            # this carries what that lookup would have looked like as a live
            # tool call — eoc_processor uses it to synthesize an equivalent
            # tool-call/tool-result message pair before extraction runs, so
            # the id-verification guardrail in session_extract still has a
            # real tool-result message to check against.
            "eager_tool_resolution": recorded_metadata.get("eagerToolResolution"),
            # The rep's raw pre-selected HCP/HCO ids, independent of whether
            # the eager live lookup above found them — see
            # libs/vapi_utils/pre_selected_context.py's pre_selected_ids for
            # why the two can diverge. eoc_processor uses this as a
            # known-id override for post-call extraction.
            "pre_selected_ids": recorded_metadata.get("preSelectedIds"),
        }
    except Exception as e:
        logger.error(f"Failed to extract prerequisites for call {call_id}: {e}")
        capture_exception(
            e,
            tags={
                "component": "transcript_transformer",
                "function": "extract_prerequisites",
                "call_id": call_id,
            },
            extra={"error_message": str(e)},
        )
        raise


def transform_transcript_messages(
    transcript: List[Dict],
    call_id: str,
    run_id: str,
    tenant_id: Optional[str] = None,
    s2s_enabled: bool = False,
) -> List[Dict]:
    """Transform a VAPI transcript into our internal message format."""
    try:
        messages = []
        # Each message is stamped with its own entry's ``time``. An entry
        # without one inherits the previous entry's time (keeps the order);
        # a transcript with no times at all falls back to processing time.
        timestamp = _now_ms()
        pending_tool_calls = []
        pending_tool_messages = []
        pending_tool_timestamp = None
        last_human_message_index = None
        last_ai_message_index = None

        def _build_ai_message(
            text: Optional[str],
            current_run_id: str,
            message_id: Optional[str] = None,
            entry_id: Optional[str] = None,
            tool_calls: Optional[List[Dict]] = None,
            message_timestamp: Optional[int] = None,
        ) -> Dict:
            content = []
            if text:
                content = [
                    {
                        "type": "text",
                        "text": replace_medical_terms(
                            text, tenant_id=tenant_id, s2s_enabled=s2s_enabled
                        ),
                        "index": 0,
                    }
                ]

            return {
                "type": "ai",
                "data": {
                    "content": content,
                    "additional_kwargs": {
                        "timestamp": message_timestamp or timestamp,
                        "call_id": call_id,
                        "message_id": message_id or entry_id or str(uuid.uuid4()),
                        "run_id": current_run_id,
                    },
                    "response_metadata": {},
                    "type": "ai",
                    "name": None,
                    "id": entry_id,
                    "example": False,
                    "tool_calls": tool_calls or [],
                    "invalid_tool_calls": [],
                    "usage_metadata": None,
                },
            }

        def _flush_pending_tool_turn(current_run_id: str) -> None:
            nonlocal pending_tool_calls, pending_tool_messages, last_ai_message_index
            nonlocal pending_tool_timestamp

            if not pending_tool_calls and not pending_tool_messages:
                return

            messages.append(
                _build_ai_message(
                    text=None,
                    current_run_id=current_run_id,
                    tool_calls=list(pending_tool_calls),
                    message_timestamp=pending_tool_timestamp,
                )
            )
            last_ai_message_index = len(messages) - 1
            messages.extend(pending_tool_messages)
            pending_tool_calls = []
            pending_tool_messages = []
            pending_tool_timestamp = None

        for entry in transcript:
            role = entry.get("role", "")
            content = entry.get("message", "")
            current_run_id = run_id or str(uuid.uuid4())
            source = entry.get("source", None)
            timestamp = _entry_time_ms(entry) or timestamp

            if role == "user":
                _flush_pending_tool_turn(current_run_id)
                messages.append(
                    {
                        "type": "human",
                        "data": {
                            "content": replace_medical_terms(
                                content, tenant_id=tenant_id, s2s_enabled=s2s_enabled
                            ),
                            "additional_kwargs": {
                                "timestamp": timestamp,
                                "call_id": call_id,
                                "message_id": entry.get("id", str(uuid.uuid4())),
                                "run_id": current_run_id,
                            },
                            "response_metadata": {},
                            "type": "human",
                            "name": None,
                            "id": entry.get("id"),
                            "example": False,
                        },
                    }
                )
                last_human_message_index = len(messages) - 1

            elif (role == "bot" or role == "assistant") and source != "force-say":
                cleaned = _strip_tool_call_text(content)
                if content and not cleaned:
                    continue
                content = cleaned
                if _should_skip_transcript_bot_message(content):
                    logger.debug(
                        "Skipping synthetic VAPI bot transcript message for call %s: %s",
                        call_id,
                        content,
                    )
                    continue
                _flush_pending_tool_turn(current_run_id)
                ai_message = _build_ai_message(
                    text=content,
                    current_run_id=current_run_id,
                    entry_id=entry.get("id"),
                )
                messages.append(ai_message)
                last_ai_message_index = len(messages) - 1

            elif role == "tool_calls":
                tool_call_id = entry.get("toolCalls")[0].get("id")
                tool_call_name = entry.get("toolCalls")[0].get("function")["name"]
                str_tool_call_args = entry.get("toolCalls")[0].get("function")[
                    "arguments"
                ]
                msg_id = str(uuid.uuid4())

                tool_call_result = next(
                    (
                        item
                        for item in transcript
                        if item.get("role") == "tool_call_result"
                        and (
                            item.get("toolCallId") == tool_call_id
                            or (
                                not item.get("toolCallId")
                                and item.get("name") == tool_call_name
                            )
                        )
                    ),
                    None,
                )
                tool_result_timestamp = (
                    _entry_time_ms(tool_call_result or {}) or timestamp
                )

                tool_details = None
                # Renderable card payloads (chart / map / target list) live on the
                # tool's extra_kwargs (tc_meta), or on a nested additional_kwargs.
                # Carry them through so voice sessions restore the cards on reload;
                # without this only tool_details survives and the cards vanish.
                card_payloads = {}
                result_metadata = (tool_call_result or {}).get("metadata")
                if result_metadata:
                    tc_meta_list = result_metadata.get("toolCalls", [])
                    if tc_meta_list:
                        tc_meta = tc_meta_list[0]
                        additional_kwargs = tc_meta.get("additional_kwargs")
                        tool_details_value = tc_meta.get("tool_details")
                        if additional_kwargs and "tool_details" in additional_kwargs:
                            tool_details = additional_kwargs["tool_details"]
                        elif tool_details_value:
                            tool_details = tool_details_value
                        for card_key in RENDERABLE_CARD_KEYS:
                            card_value = tc_meta.get(card_key)
                            if card_value is None and additional_kwargs:
                                card_value = additional_kwargs.get(card_key)
                            if card_value is not None:
                                card_payloads[card_key] = card_value

                tool_message = {
                    "type": "tool",
                    "data": {
                        "content": (tool_call_result or {}).get("result"),
                        "artifact": None,
                        "additional_kwargs": {
                            "tool_display_name": tool_call_name,
                            "timestamp": tool_result_timestamp,
                            "message_id": msg_id,
                            "run_id": run_id,
                            "tool_details": tool_details,
                            **card_payloads,
                        },
                        "tool_call_id": tool_call_id,
                        "name": tool_call_name,
                        "response_metadata": {},
                        "id": msg_id,
                        "type": "tool",
                        "status": "success",
                    },
                }

                tool_call_payload = {
                    "name": tool_call_name,
                    "args": safe_parse_json(str_tool_call_args),
                    "id": tool_call_id,
                    "type": "tool_call",
                }
                # If the last visible AI message happened before the latest user turn,
                # the tool acknowledgement was spoken-only and suppressed. In that case,
                # attach the tool call to the next visible AI message instead.
                if last_ai_message_index is not None and (
                    last_human_message_index is None
                    or last_ai_message_index > last_human_message_index
                ):
                    messages[last_ai_message_index].setdefault("data", {}).setdefault(
                        "tool_calls", []
                    ).append(tool_call_payload)
                    messages.append(tool_message)
                else:
                    if pending_tool_timestamp is None:
                        pending_tool_timestamp = timestamp
                    pending_tool_calls.append(tool_call_payload)
                    pending_tool_messages.append(tool_message)

        _flush_pending_tool_turn(run_id or str(uuid.uuid4()))

        return messages

    except Exception as e:
        logger.error(f"Failed to transform transcript messages for call {call_id}: {e}")
        capture_exception(
            e,
            tags={
                "component": "transcript_transformer",
                "function": "transform_transcript_messages",
                "call_id": call_id,
            },
            extra={"error_message": str(e), "transcript_length": len(transcript)},
        )
        raise


def build_plaintext_transcript(messages: List[Dict]) -> str:
    """
    Convert internal messages list to a plain-text transcript in AI: / User: format.

    ai   → "AI: {text}"
    human → "User: {text}"
    tool  → skipped (tool results surface via the AI's next spoken response)
    """
    lines = []
    for msg in messages:
        msg_type = msg.get("type", "")
        data = msg.get("data") or {}
        content = data.get("content", "")

        if msg_type == "human":
            if content:
                lines.append(f"User: {content}")

        elif msg_type == "ai":
            # content is either a plain string or a list of content blocks
            if isinstance(content, list):
                text = " ".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ).strip()
            else:
                text = str(content).strip()
            if text:
                lines.append(f"AI: {text}")

        # tool messages are intentionally skipped

    return "\n".join(lines)
