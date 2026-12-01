"""
Generic voice tool invocation. Parses VAPI tool-call requests, resolves the
tool (an enabled builtin, else the tenant's ``ToolProvider``'s), fills its declared voice needs, invokes
it, and returns VAPI-format results. No tool names or tenant-specific logic here.

Copied from ``workflow/services/tool_invocation_service.py``. Changes: tracing
through ``connectors.llm.tracing`` (the recorded copy of ``langfuse_client``);
the tool comes from the client's ``ToolProvider`` and its arguments are the
tool's ``voice_arguments`` with its ``voice_needs`` filled by the injector
(what the client's ``build_tool_args`` did, now declared per tool).
"""

import json
from typing import Any, Dict, Optional

from libs.logging.logging import get_logger

from control_plane.agent.tools.injector import ToolInjector
from control_plane.agent.tools.registry import route_tool_name, tool_by_name
from control_plane.connectors.llm.tracing import apply_langfuse

logger = get_logger(__name__)

# LiveKit data-channel topic the vox worker forwards `publish` entries to; the
# frontend voice overlay subscribes to it. See _build_publish_events.
_UI_ACTION_TOPIC = "ui_action"

# extra_kwargs keys that carry a renderable UI payload, mapped to the FE
# discriminator (`payload.type`) the voice overlay switches on. The `content`
# is passed verbatim — it already matches the FE component prop shape
# (ChartData for chart_data, MapCard.model_dump for map_card).
_UI_PAYLOAD_KEYS = {
    "chart_data": "chart_data",
    "map_card": "map_card",
    "target_list_card": "target_list",
    # render_table. On voice this is the only channel a table can reach the
    # screen by; chat gets the same payload as a ``table_data`` SSE event from
    # ``agent.streaming.table_card_events``.
    "table_data": "table_data",
}


def _build_publish_events(extra_kwargs: Optional[Dict[str, Any]]) -> list:
    """
    Translate UI payloads on a tool result's extra_kwargs into vox `publish`
    entries. vox forwards each entry to the LiveKit `ui_action` topic, and the
    frontend renders it as a live card during a voice call.

    Tenant-agnostic: keys only on extra_kwargs, never on tenant or tool name.
    Returns [] when there is nothing to publish.
    """
    if not isinstance(extra_kwargs, dict):
        return []
    events = []
    for key, payload_type in _UI_PAYLOAD_KEYS.items():
        content = extra_kwargs.get(key)
        if isinstance(content, dict) and content:
            events.append(
                {
                    "topic": _UI_ACTION_TOPIC,
                    "reliable": True,
                    "payload": {"type": payload_type, "content": content},
                }
            )
    return events


def _get_value(obj: Any, key: str, default: Any = None) -> Any:
    """Get attribute or dict key; support both dict and object access."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _metadata_to_dict(metadata: Any) -> Dict[str, Any]:
    """Normalize metadata to a dict for the tool's voice arguments and needs."""
    if isinstance(metadata, dict):
        return metadata
    if metadata is None:
        return {}
    return {
        "userId": getattr(metadata, "userId", None),
        "tamUserId": getattr(metadata, "tamUserId", None),
        "tam_user_id": getattr(metadata, "tam_user_id", None),
        "persona": getattr(metadata, "persona", None),
        "sessionId": getattr(metadata, "sessionId", None),
        # Rep device/map location for Smart Routing tools (query_territory /
        # plan_my_day). Without these the voice location needs never see
        # coords and territory/plan-day always hit the "share location" fallback.
        "latitude": getattr(metadata, "latitude", None),
        "longitude": getattr(metadata, "longitude", None),
        "lat": getattr(metadata, "lat", None),
        "lng": getattr(metadata, "lng", None),
    }


def _parse_vapi_tool_request(
    request: Any,
) -> tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Extract tool_call_id, function arguments, and metadata from VAPI tool-call request."""
    if isinstance(request, dict):
        message_data = request.get("message", {})
        tool_call_list = _get_value(message_data, "toolCallList", [])
        assistant_data = _get_value(message_data, "assistant", {})
        metadata = _get_value(assistant_data, "metadata", {}) or {}
    else:
        message_data = request.message
        tool_call_list = getattr(message_data, "toolCallList", [])
        assistant_data = getattr(message_data, "assistant", None)
        metadata = _get_value(assistant_data, "metadata", {}) if assistant_data else {}

    if not tool_call_list:
        raise ValueError("Request has no toolCallList")

    tool_call = tool_call_list[0]
    tool_call_id = _get_value(tool_call, "id", "")
    function_data = _get_value(tool_call, "function", {})
    arguments = _get_value(function_data, "arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments else {}

    return tool_call_id, arguments, _metadata_to_dict(metadata)


class VoiceToolRunner:
    """Single entry point for invoking a tool by tenant and tool_id (route slug)."""

    def __init__(self, injector: Optional[ToolInjector] = None) -> None:
        self.injector = injector or ToolInjector()

    @staticmethod
    def tool_id_to_name(tenant_id: str, tool_id: str) -> Optional[str]:
        """Return the tool name for a route tool_id, or None if unknown: an
        enabled builtin's slug, else the tenant provider's."""
        return route_tool_name(tenant_id, tool_id)

    async def invoke(
        self, tenant_id: str, tool_id: str, request: Any
    ) -> Dict[str, Any]:
        """
        Parse request, resolve tenant's tool via its provider, fill its voice needs,
        invoke it, return VAPI-format response.
        Raises ValueError for unknown tool_id or missing tool.
        """
        tool_name = route_tool_name(tenant_id, tool_id)
        if not tool_name:
            raise ValueError(f"Unknown tool_id: {tool_id}")

        tool = tool_by_name(tenant_id, tool_name)
        if not tool:
            raise ValueError(f"Tool {tool_name} not found for tenant")

        tool_call_id, arguments, metadata = _parse_vapi_tool_request(request)
        tool_args = self.injector.voice_args(tool, arguments, metadata)

        logger.debug(
            f"Invoking workflow tool tenant_id={tenant_id}, tool_id={tool_id}, tool_call_id={tool_call_id}"
        )
        tool_config = apply_langfuse(
            session_id=metadata.get("sessionId"),
            user_id=metadata.get("userId"),
            trace_name=f"tool:{tool_name}",
            tags=["tool", tool_name],
            tenant_id=tenant_id,
        )
        result = await tool.run(tool_args, config=tool_config)

        context = result.get("context", "")
        extra_kwargs = result.get("extra_kwargs")

        logger.info(
            f"[tool_invocation] tool={tool_name} context_preview={context[:120] if context else 'EMPTY'}"
        )

        response = {
            "results": [
                {
                    "toolCallId": tool_call_id,
                    "result": context,
                }
            ]
        }
        if extra_kwargs is not None:
            response["results"][0]["metadata"] = {"toolCalls": [extra_kwargs]}

        # Live UI cards over voice: forward chart_data / map_card payloads to the
        # LiveKit `ui_action` topic via vox. Additive — leaves results/metadata
        # untouched so the transcript-enrichment path is unaffected.
        publish = _build_publish_events(extra_kwargs)
        if publish:
            response["publish"] = publish
            logger.info(
                f"[tool_invocation] tool={tool_name} publishing "
                f"{[e['payload']['type'] for e in publish]} to {_UI_ACTION_TOPIC}"
            )

        return response


__all__ = ["VoiceToolRunner"]
