"""``Voice``: the one door to the voice feature for routes and other features."""

from __future__ import annotations

from typing import Any, Dict, Optional

from libs.data_models.vapi_webhook_model import WebhookPayload
from libs.data_models.voice_calls.voice_calls import CallIdRequest, CallIdResponse

from control_plane.agent import AgentOrchestration
from control_plane.auth import User
from control_plane.connectors.llm.transcription import is_supported_mime_type
from control_plane.features.voice.services import dictation
from control_plane.features.voice.services.get_analysis import GetAnalysisService
from control_plane.features.voice.services.voice_call import VoiceCallService
from control_plane.features.voice.services.web_call import VapiProxyService
from control_plane.features.voice.services.webhook import VapiWebhookService


class Voice:
    """Start web voice calls, accept the voice providers' webhooks, run the
    voice agent's tool calls and transcribe dictation clips."""

    async def create_web_call(
        self, body: Dict[str, Any], user: User, user_agent: Optional[str] = None
    ) -> Dict[str, Any]:
        return await VapiProxyService.create_web_call(body, user, user_agent)

    async def handle_webhook(
        self, payload: WebhookPayload, request: Optional[Any] = None
    ) -> str:
        return await VapiWebhookService.handle_vapi_webhook(payload, request)

    def supports_audio(self, content_type: Optional[str]) -> bool:
        return is_supported_mime_type(content_type)

    async def transcribe_dictation(
        self, audio: bytes, content_type: str, tenant_id: Optional[str] = None
    ) -> str:
        """The clip's text; raises ``DictationError`` when every provider fails."""
        return await dictation.transcribe(audio, content_type, tenant_id=tenant_id)

    # ---------- the voice agent's tool calls (VAPI / voice-vendor) ----------
    # Were the orchestration feature's; the tools run through the agent harness.

    def tool_name(self, tenant: str, tool_id: str) -> Optional[str]:
        return AgentOrchestration().voice_tool_name(tenant, tool_id)

    async def invoke_tool(self, tenant: str, tool_id: str, body: Any) -> Dict[str, Any]:
        return await AgentOrchestration().invoke_voice_tool(tenant, tool_id, body)

    async def get_analysis(self, body: Any, tenant: str):
        return await GetAnalysisService.process_analysis(body, tenant)

    async def store_call_id(
        self, request: CallIdRequest, user_id: str
    ) -> CallIdResponse:
        return await VoiceCallService.store_call_id(request, user_id)


__all__ = ["Voice"]
