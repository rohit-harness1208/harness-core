"""
Synthesizes a tool-call/tool-result message pair standing in for a lookup
tool that ``get_post_call_agent_config`` resolved eagerly, server-side,
before the call connected — skipping the live in-call tool call entirely as
a latency optimization (see ``VapiToolsProvider.resolve_pre_selected_context``).

Shared by every downstream consumer that only trusts an hcp/site id found in
a real tool-result message and would otherwise silently lose it:
``eoc_processor``'s ``session_extract`` extraction input, and
``ClientAWorkflowProvider.generate_and_save_conversation_summary``'s CRM-summary
prompt (whose own ``<tool_call_results>`` block is built the same way, from
``type: "tool"`` messages — see ``conversation_summary_prompt.py``).
"""

import uuid
from typing import Any, Dict, List, Optional


def build_eager_tool_resolution_messages(
    eager_tool_resolution: Dict[str, Any], run_id: Optional[str]
) -> List[Dict[str, Any]]:
    """Synthesize an AI-tool-call + tool-result message pair, identical in
    shape to what ``transform_transcript_messages`` would have produced had
    the resolved tool actually been called live during the conversation.

    Used ONLY as extra input for a consumer that reads tool-result messages
    (extraction, summary prompt) — never persisted as the real transcript.
    """
    tool_call_id = f"eager-{uuid.uuid4()}"
    tool_name = eager_tool_resolution.get("tool_name")
    return [
        {
            "type": "ai",
            "data": {
                "content": [],
                "additional_kwargs": {
                    "timestamp": None,
                    "call_id": None,
                    "message_id": str(uuid.uuid4()),
                    "run_id": run_id,
                },
                "response_metadata": {},
                "type": "ai",
                "name": None,
                "id": None,
                "example": False,
                "tool_calls": [
                    {
                        "name": tool_name,
                        "args": eager_tool_resolution.get("tool_args") or {},
                        "id": tool_call_id,
                        "type": "tool_call",
                    }
                ],
                "invalid_tool_calls": [],
                "usage_metadata": None,
            },
        },
        {
            "type": "tool",
            "data": {
                "content": {
                    "context": eager_tool_resolution.get("context"),
                    "extra_kwargs": {
                        "tool_display_name": tool_name,
                        "tool_details": None,
                    },
                },
                "artifact": None,
                "additional_kwargs": {
                    "tool_display_name": tool_name,
                    "message_id": str(uuid.uuid4()),
                    "run_id": run_id,
                    "tool_details": None,
                },
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "response_metadata": {},
                "id": str(uuid.uuid4()),
                "type": "tool",
                "status": "success",
            },
        },
    ]
