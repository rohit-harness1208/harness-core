"""Voice routes: the VAPI / voice-vendor webhook, the web call and dictation.

Copied from ``vapi/routes/vapi.py``, ``vapi/routes/vapi_proxy.py`` and
``dictation/routes/dictation.py``. Changes:

- They call ``Voice`` (``get_voice``); ``CurrentUser`` replaces
  ``get_required_user`` (the ``protected`` group authenticates once).
- ``VoiceRequestError`` from the services is answered with the same
  ``HTTPException`` the old services raised.
- ``/vapi/webhook`` is in the ``public`` group (it is on the old ACL exclusion
  list) and checks the VAPI / voice-vendor secret *inside* the handler, after the
  payload is validated and within its error handling, as before.
- ``/call/web``'s admin-in-prod check reads ``ENVIRONMENT`` raw (Settings
  ``voice.environment``), comparing it with "prod" exactly as before.
- ``/dictation/transcribe`` gates on the shared ``AccessService``
  ``require_feature_enabled`` (the auth copy of ``admin_gate``'s, conditions
  read through the client's ``UserAttributeSource``); its fallback tenant is the
  deployment's (Settings) instead of a raw ``TENANT_NAME`` read.

Routers:

- ``vapi_webhook_router`` (public): ``/vapi/webhook`` (old ``vapi.routes.vapi``).
- ``web_call_router`` (protected): ``/call/web`` (old ``vapi.routes.vapi_proxy``).
- ``dictation_router`` (protected): ``/dictation/transcribe`` (old
  ``dictation.routes.dictation``).
- ``live_call_router`` (protected, new): ``/voice/live/session`` and
  ``/voice/live/session/{live_session_id}/end``, for a client whose voice
  connector starts live browser sessions (``gpt_live``); mounted only for
  such a client (``api/app.py``), so the other clients' routes are unchanged.
"""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from libs.data_models.vapi_webhook_model import WebhookPayload
from libs.logging.logging import get_logger
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from control_plane.api.dependencies import get_live_calls, get_voice
from control_plane.auth.dependencies import (
    CurrentTenant,
    CurrentUser,
    check_voice_secret,
    get_access_service,
)
from control_plane.auth.services.access import AccessService
from control_plane.config import get_settings
from control_plane.features.voice import (
    DictationError,
    LiveCalls,
    Voice,
    VoiceRequestError,
)

logger = get_logger(__name__)

vapi_webhook_router = APIRouter(prefix="/vapi", tags=["vapi"])
web_call_router = APIRouter(tags=["vapi-proxy"])
dictation_router = APIRouter(prefix="/dictation", tags=["dictation"])
live_call_router = APIRouter(prefix="/voice/live", tags=["voice-live"])

VoiceDep = Annotated[Voice, Depends(get_voice)]
LiveCallsDep = Annotated[LiveCalls, Depends(get_live_calls)]
AccessDep = Annotated[AccessService, Depends(get_access_service)]

# Matches OpenAI's upload cap; a few minutes of opus/aac is well under 5 MB.
MAX_AUDIO_BYTES = 25 * 1024 * 1024


def _http(error: VoiceRequestError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.detail)


@vapi_webhook_router.post("/webhook")
async def handle_vapi_webhook(
    request: Request, payload: WebhookPayload, voice: VoiceDep
):
    """
    Handle VAPI webhook and queue for processing.

    This endpoint:
    1. Validates the webhook secret (X-Vapi-Secret header)
    2. Validates the webhook payload
    3. Extracts necessary identifiers
    4. Publishes message to SQS queue
    5. Returns success response
    """
    try:
        # Detect provider and validate the appropriate secret

        if request:
            acme_source = request.headers.get("X-acme-Source")
            if acme_source == "vox":
                logger.debug(
                    "Incoming voice-vendor webhook — validating voice-vendor header"
                )
            else:
                logger.debug("Incoming VAPI webhook — validating VAPI secret")
            check_voice_secret(request)

        result = await voice.handle_webhook(payload, request)

        return {
            "status": "accepted",
            "message": "Webhook received and queued for processing",
            "result": result,
        }

    except VoiceRequestError as e:
        raise _http(e)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            f"Unexpected error in webhook handler: {str(e)}",
            extra={
                "error": str(e),
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@web_call_router.post("/call/web")
async def vapi_proxy(request: Request, user: CurrentUser, voice: VoiceDep):
    """
    Secure VAPI proxy endpoint that prevents frontend from seeing assistant configuration.

    Frontend sends minimal request → Backend generates full config → Calls VAPI → Returns connection details only.
    This prevents attackers from modifying system prompts, tools, or cached data.

    SECURITY: Now requires JWT authentication to prevent:
    - Unauthorized VAPI call creation (cost abuse)
    - Session creation with fake user IDs
    - DoS attacks through call spamming
    """
    # Parse request body
    try:
        body = await request.body()
    except ClientDisconnect:
        logger.info("Client disconnected before the voice call request was received")
        raise HTTPException(status_code=499, detail="Client disconnected") from None
    try:
        body_json = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Invalid JSON body") from None
    if not isinstance(body_json, dict):
        raise HTTPException(status_code=400, detail="Request body must be an object")
    logger.info(f"vapi_proxy ROLE: {user.role}")

    # A calendar-driven "Start Call" (Planned/Saved call) carries crm_context.callId.
    # Admins can't start one in prod — same testing/support-only rule as
    # submit's admin-in-prod block (crm.py._ensure_admin_not_writing_in_prod).
    assistant = body_json.get("assistant") or {}
    if assistant.get("session_type") == "post_call":
        crm_context = (assistant.get("metadata") or {}).get("crm_context") or {}
        if (
            crm_context.get("callId")
            and get_settings().voice.environment == "prod"
            and user.role != "user"
        ):
            raise HTTPException(
                status_code=403,
                detail=(
                    "Admins can't start a planned/saved CRM call from the "
                    "calendar in production."
                ),
            )

    # Extract user agent from request headers
    user_agent = request.headers.get("user-agent")

    # Delegate to service layer
    try:
        return await voice.create_web_call(body_json, user, user_agent)
    except VoiceRequestError as e:
        raise _http(e)


class DictationResponse(BaseModel):
    text: str


@dictation_router.post("/transcribe", response_model=DictationResponse)
async def transcribe_dictation(
    request: Request,
    user: CurrentUser,
    tenant: CurrentTenant,
    voice: VoiceDep,
    access: AccessDep,
) -> DictationResponse:
    """Transcribe a recorded clip sent as the raw request body.

    The body is the MediaRecorder blob itself (Content-Type: audio/webm,
    audio/mp4, ...), so no multipart parsing is needed.
    """
    tenant_name = tenant.data_tenant
    await access.require_feature_enabled(
        "is_precall_dictate_enabled", tenant_name, user, label="Dictation"
    )

    content_type = request.headers.get("content-type")
    if not voice.supports_audio(content_type):
        raise HTTPException(
            status_code=415, detail=f"Unsupported audio type: {content_type}"
        )

    declared_length = request.headers.get("content-length")
    if declared_length and declared_length.isdigit():
        if int(declared_length) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Recording is too long")

    audio = await request.body()
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording is too long")
    if not audio:
        raise HTTPException(status_code=400, detail="Empty recording")

    try:
        text = await voice.transcribe_dictation(
            audio, content_type, tenant_id=tenant.data_tenant
        )
    except DictationError as exc:
        logger.error(f"dictation: transcription failed user={user.sub}: {exc}")
        raise HTTPException(
            status_code=502, detail="Couldn't transcribe audio. Please try again."
        )
    return DictationResponse(text=text)


class LiveCallRequest(BaseModel):
    """The browser's WebRTC offer (``RTCPeerConnection.localDescription.sdp``,
    after ICE gathering, with the ``oai-events`` data channel created).
    ``session_id``: the caller's chat session the call continues (its history
    is the call's context and the call is saved to it); omitted, a new voice
    session."""

    sdp: str
    session_id: str | None = None
    #: the frontend's design system (``{tokens, components, rules, ui_modes}``): the agent
    #: that answers the call builds its cards from it, as in chat
    design_system: dict[str, Any] | None = None


class LiveCallResponse(BaseModel):
    """What the browser needs next: apply ``sdp_answer`` as the remote
    description (type ``answer``), then wait for ``session.started`` on the
    data channel. ``live_session_id`` ends the call; ``session_id`` is ours."""

    provider: str
    session_id: str
    live_session_id: str
    model: str | None = None
    sdp_answer: str


class LiveCallEnded(BaseModel):
    ended: bool


@live_call_router.post("/session", response_model=LiveCallResponse, status_code=201)
async def start_live_call(
    body: LiveCallRequest,
    user: CurrentUser,
    tenant: CurrentTenant,
    calls: LiveCallsDep,
) -> LiveCallResponse:
    """Start a live voice call (GPT-Live): our backend creates the session from
    the browser's SDP offer with the client's voice prompt and starts the
    server-side controller that answers delegations with the agent."""
    try:
        result = await calls.start(
            user,
            body.sdp,
            tenant.data_tenant,
            session_id=body.session_id,
            design_system=body.design_system,
        )
    except VoiceRequestError as e:
        raise _http(e)
    return LiveCallResponse(**result)


@live_call_router.post("/session/{live_session_id}/end", response_model=LiveCallEnded)
async def end_live_call(
    live_session_id: str, user: CurrentUser, calls: LiveCallsDep
) -> LiveCallEnded:
    """Close one of the caller's live calls from the server (the browser can
    also send ``session.close`` on its data channel). ``ended`` is False when
    the call is not running in this process (already over, or another one)."""
    try:
        return LiveCallEnded(ended=await calls.end(user, live_session_id))
    except VoiceRequestError as e:
        raise _http(e)


__all__ = [
    "dictation_router",
    "live_call_router",
    "vapi_webhook_router",
    "web_call_router",
]
