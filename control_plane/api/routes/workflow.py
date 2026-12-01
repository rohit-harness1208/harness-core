"""The chat workflow and its voice-tool routes.

Copied from ``workflow/routes/workflow.py`` and ``workflow/routes/tools.py``.
Changes:

- They call conversations' ``Chat`` (``get_chat``) for chat turns and their
  streams, and ``Voice`` (``get_voice``) for the voice tools and call ids (both
  were the orchestration feature's ``Orchestration``); ``CurrentUser`` replaces
  ``get_required_user`` (the ``protected`` group authenticates once).
- ``source == "polaris_hq"`` is answered with **410 Gone** first (Polaris HQ is
  removed); it used to be 403 for non-admins and the Polaris agent for admins.
- ``WorkflowRequestError`` from the services is answered with the same
  ``HTTPException`` the old services raised.
- ``/workflow/tools/...`` is in the ``public`` group (it is on the old ACL
  exclusion list) and checks the VAPI / voice-vendor secret *inside* the handler,
  after the "received" log and within its error handling, exactly as before (the
  ``voice`` group would check it earlier, as a dependency).
- The device-location headers are read with the api's copy of
  ``libs.commons.device_location.device_location_from_headers``.

Routers:

- ``workflow_router`` (protected): ``/workflow/execute-streaming`` and the four
  ``/workflow/stream/...`` reads, in the old order (old
  ``workflow.routes.workflow``), then ``/workflow/call-id`` (old
  ``workflow.routes.tools``).
- ``workflow_tools_router`` (public): ``/workflow/tools/{tenant}/{tool_id}``.
"""

import asyncio
import time
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import StreamingResponse
from libs.data_models.streaming.streaming_models import StreamingStatusResponse
from libs.data_models.voice_calls.voice_calls import CallIdRequest, CallIdResponse
from libs.data_models.workflow.workflow_models import MessageRequest
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_chat, get_voice
from control_plane.api.device_location import device_location_from_headers
from control_plane.auth.dependencies import (
    CurrentUser,
    check_voice_secret,
)
from control_plane.features.conversations import Chat, WorkflowRequestError
from control_plane.features.voice import Voice

logger = get_logger(__name__)

workflow_router = APIRouter(prefix="/workflow", tags=["workflow"])
workflow_tools_router = APIRouter(prefix="/workflow", tags=["workflow"])

ChatDep = Annotated[Chat, Depends(get_chat)]
VoiceDep = Annotated[Voice, Depends(get_voice)]

POLARIS_REMOVED_DETAIL = "Polaris HQ has been removed."


def _http(error: WorkflowRequestError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.detail)


@workflow_router.post("/execute-streaming", response_model=StreamingStatusResponse)
async def process_message_streaming(
    request: MessageRequest,
    http_request: Request,
    user: CurrentUser,
    chat: ChatDep,
):
    """Process a message through the Harness workflow with streaming support."""
    try:
        if request.source == "polaris_hq":
            raise HTTPException(status_code=410, detail=POLARIS_REMOVED_DETAIL)

        # Extract user agent from request headers
        user_agent = http_request.headers.get("user-agent")

        # Device location from optional X-Device-Latitude / X-Device-Longitude
        # headers (same generic channel as the territory REST routes). Absent or
        # malformed headers yield (None, None) and preserve the graceful
        # "share your location / name a place" fallback in the Smart Routing tools.
        latitude, longitude = device_location_from_headers(http_request.headers)

        result = await chat.execute_streaming(
            message=request.query,
            user_id=user.sub or user.id,
            session_id=request.session_id,
            session_type=request.session_type,
            thread_id=request.thread_id,
            tam_user_id=request.tam_user_id,
            user_agent=user_agent,
            source=request.source,
            user=user,
            latitude=latitude,
            longitude=longitude,
            # Who the rep opened this session about (directory flashcard). Rides the
            # same options["metadata"] channel as the coords above.
            pre_selected_context=request.pre_selected_context,
            design_system=request.design_system,
        )

        return result

    except WorkflowRequestError as e:
        raise _http(e)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to execute: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to start streaming workflow: {str(e)}"
        )


async def stream_with_history(
    chat: Chat, session_id: str, run_id: Optional[str] = None
):
    """Generator that first yields past events, then continues with real-time streaming."""
    import json

    # Replay buffered events from Redis list
    try:
        past_events_str = await chat.past_events(session_id, run_id)
        if past_events_str:
            past_events = json.loads(past_events_str)
            for event_obj in past_events:
                sse_data = f"data: {json.dumps(event_obj, ensure_ascii=False)}\n\n"
                yield sse_data
    except Exception:
        pass

    # Continue with real-time streaming
    async for event in chat.streaming_bus.subscribe(session_id):
        yield event


@workflow_router.get("/stream/{session_id}/{run_id}/status")
async def get_streaming_status(
    session_id: str, run_id: str, user: CurrentUser, chat: ChatDep
):
    if not session_id or not run_id:
        raise HTTPException(status_code=400, detail="Session ID or Run ID is missing")
    has_access = await chat.validate_session_access(session_id, user.sub or user.id)
    if not has_access:
        raise HTTPException(
            status_code=403,
            detail="Access denied. Session does not belong to this user.",
        )
    return await chat.stream_status(session_id, run_id)


@workflow_router.get("/stream/{session_id}")
async def stream_events_session(
    session_id: str,
    user: CurrentUser,
    chat: ChatDep,
):
    """SSE endpoint (session-only, no run_id) — kept for frontend backward compatibility."""
    try:
        if not session_id:
            raise HTTPException(status_code=400, detail="Session ID is required")

        has_access = await chat.validate_session_access(session_id, user.sub or user.id)
        if not has_access:
            raise HTTPException(
                status_code=403,
                detail="Access denied. Session does not belong to this user.",
            )

        return StreamingResponse(
            stream_with_history(chat, session_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to connect to stream: {str(e)}"
        )


@workflow_router.get("/stream/{session_id}/{run_id:path}")
async def stream_events(
    session_id: str,
    user: CurrentUser,
    chat: ChatDep,
    run_id: Optional[str] = Path(description="Optional run ID"),
):
    """SSE endpoint for clients to connect and receive real-time events for a session."""
    try:
        # Validate session access (basic check - could be enhanced)
        if not session_id:
            raise HTTPException(status_code=400, detail="Session ID is required")

        # Validate session ownership
        has_access = await chat.validate_session_access(session_id, user.sub or user.id)
        if not has_access:
            raise HTTPException(
                status_code=403,
                detail="Access denied. Session does not belong to this user.",
            )

        return StreamingResponse(
            stream_with_history(chat, session_id, run_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Cache-Control",
            },
        )

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to connect to stream: {str(e)}"
        )


@workflow_router.get("/stream/{session_id}/{run_id}/past")
async def get_past_event_stream_for_session(
    session_id: str, run_id: str, user: CurrentUser, chat: ChatDep
):
    if not session_id or not run_id:
        raise HTTPException(status_code=400, detail="Session ID or Run ID is missing")
    has_access = await chat.validate_session_access(session_id, user.sub or user.id)
    if not has_access:
        raise HTTPException(
            status_code=403,
            detail="Access denied. Session does not belong to this user.",
        )
    return await chat.past_events(session_id, run_id)


# ---------- old workflow.routes.tools ----------


@workflow_tools_router.post("/tools/{tenant}/{tool_id}")
async def invoke_tool(
    tenant: str,
    tool_id: str,
    request: Request,
    voice: VoiceDep,
):
    """Single route for workflow tool calls: /api/workflow/tools/<tenant>/<tool_id>. No tool names in route."""
    route_start = time.monotonic()
    logger.info(f"[voice-tool] RECEIVED tenant={tenant} tool_id={tool_id}")

    try:
        if request:
            check_voice_secret(request)
        request_body = await request.json()

        logger.info(
            f"[voice-tool] DISPATCHING tool_id={tool_id} after {time.monotonic() - route_start:.2f}s"
        )

        if tool_id == "get-analysis":
            return_value = await voice.get_analysis(request_body, tenant)
        else:
            if voice.tool_name(tenant, tool_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail="Unknown tool",
                )
            return_value = await voice.invoke_tool(tenant, tool_id, request_body)

        elapsed = time.monotonic() - route_start
        logger.info(f"[voice-tool] COMPLETED tool_id={tool_id} in {elapsed:.1f}s")
        return return_value
    except asyncio.CancelledError:
        elapsed = time.monotonic() - route_start
        logger.warning(
            f"[voice-tool] CONNECTION CLOSED by client after {elapsed:.1f}s tool_id={tool_id} — voice agent likely timed out or call ended"
        )
        raise
    except WorkflowRequestError as e:
        raise _http(e)
    except HTTPException:
        raise
    except ValueError as e:
        logger.warning(f"Tool invocation error: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        elapsed = time.monotonic() - route_start
        logger.error(
            f"[voice-tool] FAILED tool_id={tool_id} after {elapsed:.1f}s: {str(e)}"
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to process tool",
        )


@workflow_router.post("/call-id", response_model=CallIdResponse)
async def store_call_id(
    request: CallIdRequest, user: CurrentUser, voice: VoiceDep
) -> CallIdResponse:
    """Store call ID for a session"""
    try:
        return await voice.store_call_id(request, user.sub or user.id)

    except WorkflowRequestError as e:
        raise _http(e)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to store call ID: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to store call ID: {str(e)}"
        )


__all__ = ["workflow_router", "workflow_tools_router"]
