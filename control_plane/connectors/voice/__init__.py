"""Voice connector base class and vendor plugs (VAPI, voice-vendor, GPT-Live)."""

from control_plane.connectors.voice.base import (
    VoiceCall,
    VoiceConnector,
    VoiceConnectorError,
)

__all__ = ["VoiceCall", "VoiceConnector", "VoiceConnectorError"]
