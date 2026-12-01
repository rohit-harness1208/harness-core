"""The voice socket: start a call with a voice provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VoiceCall:
    """A call created by a voice provider; fields a provider lacks are None."""

    call_id: str | None
    status: str | None
    # How the client joins: a URL (VAPI) or a room token (voice-vendor).
    connection_url: str | None = None
    token: str | None = None
    room_name: str | None = None
    participant_name: str | None = None
    expires_at: str | None = None
    # Set by voice-vendor when the call carried a simulated-user block.
    eval_run_id: str | None = None
    # GPT-Live (WebRTC): the SDP answer the browser applies as its remote
    # description; ``call_id`` is the Live session id.
    sdp_answer: str | None = None
    # The provider's whole JSON answer (the old providers' ``raw_response``).
    raw: dict[str, Any] | None = None


class VoiceConnectorError(Exception):
    """The call could not be created: the status and detail the caller answers
    with, exactly as the old providers' ``HTTPException`` carried them.

    ``str()`` is ``"<status>: <detail>"`` like ``HTTPException``'s, because the
    old providers wrapped their own errors with it (e.g. a VAPI 502 became a
    500 "Error creating VAPI call: 502: VAPI API error: ...").
    """

    def __init__(self, detail: str, status_code: int) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code

    def __str__(self) -> str:
        return f"{self.status_code}: {self.detail}"


class VoiceConnector(ABC):
    """A voice provider (VAPI, voice-vendor, ...)."""

    #: The name callers use for this provider.
    name: str = ""
    #: True for a provider whose calls the backend starts as live browser
    #: sessions with a server-side controller (GPT-Live), not ``/call/web``.
    live_sessions: bool = False

    @abstractmethod
    async def create_call(
        self, assistant_config: dict[str, Any], session_id: str, run_id: str
    ) -> VoiceCall:
        """Create a call for the given assistant configuration."""
