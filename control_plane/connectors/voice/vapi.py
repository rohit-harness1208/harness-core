"""VAPI: a transient web call with an inline (not stored) assistant.

A faithful copy of ``libs/voice/providers/vapi_provider.py``: the same request
(``requests``, 10s timeout), the same checks, and the same answers on failure,
including the old provider's rewrap. Its ``HTTPException`` was raised inside a
``try`` whose last ``except Exception`` turned it into a 500, so a VAPI error is
a 500 "Error creating VAPI call: <status>: VAPI API error: <body>" and a
response that is not JSON a 500 too. ``VoiceConnectorError`` carries those
statuses and details; the key is read from Settings (raw, like the old
``os.getenv``) on each call instead of at import.
"""

from __future__ import annotations

from typing import Any

import requests
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.voice.base import (
    VoiceCall,
    VoiceConnector,
    VoiceConnectorError,
)

logger = get_logger(__name__)

VAPI_API_URL = "https://api.vapi.ai"


class VapiVoiceConnector(VoiceConnector):
    name = "vapi"

    def __init__(self, session: Any = None) -> None:
        """``session`` replaces the ``requests`` module (tests)."""
        self._http = session or requests
        key = get_settings().voice.vapi_public_key
        if not (key.get_secret_value() if key is not None else None):
            logger.warning("VAPI_PUBLIC_KEY not configured in environment")

    async def create_call(
        self, assistant_config: dict[str, Any], session_id: str, run_id: str
    ) -> VoiceCall:
        key = get_settings().voice.vapi_public_key
        public_key = key.get_secret_value() if key is not None else None
        if not public_key:
            logger.error("VAPI_PUBLIC_KEY not configured in environment")
            raise VoiceConnectorError("VAPI public key not configured on server", 500)

        logger.debug("Creating VAPI transient web call with inline assistant config")

        try:
            # Create web call with PUBLIC KEY + transient assistant (NOT persisted in VAPI)
            vapi_response = self._http.post(
                f"{VAPI_API_URL}/call/web",
                headers={
                    "Authorization": f"Bearer {public_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "assistant": assistant_config,  # Transient config, not stored
                },
                timeout=10,
            )

            if not vapi_response.ok:
                logger.error(
                    f"VAPI API error: {vapi_response.status_code} - {vapi_response.text}"
                )
                raise VoiceConnectorError(
                    f"VAPI API error: {vapi_response.text}",
                    vapi_response.status_code,
                )

            vapi_data = vapi_response.json()
            logger.debug("VAPI transient web call created successfully")
            logger.debug(f"VAPI response keys: {list(vapi_data.keys())}")

            return VoiceCall(
                call_id=vapi_data.get("id"),
                status=vapi_data.get("status"),
                connection_url=vapi_data.get("webCallUrl"),
                token=None,  # VAPI doesn't use tokens for web calls
                raw=vapi_data,
            )

        except requests.exceptions.RequestException as e:
            logger.error(f"VAPI API request failed: {str(e)}")
            raise VoiceConnectorError(
                f"Failed to connect to VAPI service: {str(e)}", 503
            )
        except Exception as e:
            logger.error(f"Error creating VAPI call: {str(e)}")
            raise VoiceConnectorError(f"Error creating VAPI call: {str(e)}", 500)
