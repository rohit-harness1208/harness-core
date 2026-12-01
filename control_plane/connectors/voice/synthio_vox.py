"""voice-vendor: create a room; the client joins it with the returned token.

A faithful copy of ``libs/voice/providers/acme_vox_provider.py``: the same
request (``httpx``, up to 10 attempts of 3s, 1s apart), the same body (the
caller's config with ``session_id`` / ``run_id`` added to its ``metadata``, in
place, as before), and the same answers on failure, including the old
provider's rewrap. Its ``HTTPException`` was raised inside a ``try`` whose last
``except Exception`` turned it into a 500, so a vox error or the retries
running out is a 500 "Error creating voice-vendor room: <status>: ...". An unset
``acme_VOX_API_URL`` is not checked: the request goes to ``None/...`` and
fails as a 503 connect error, as before. Settings are read raw on each call
instead of at import.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.voice.base import (
    VoiceCall,
    VoiceConnector,
    VoiceConnectorError,
)

logger = get_logger(__name__)


def _mask_secret(secret: Optional[str]) -> str:
    """Mask a secret for logging: show length + a few chars, never the full value."""
    if not secret:
        return "<missing>"
    if len(secret) <= 10:
        return f"<set len={len(secret)}>"
    return f"{secret[:6]}...{secret[-4:]} (len={len(secret)})"


def _safe_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Copy headers with the Authorization bearer token masked for logging."""
    safe = dict(headers)
    auth = safe.get("Authorization")
    if auth:
        token = auth.split(" ", 1)[1] if " " in auth else auth
        safe["Authorization"] = f"Bearer {_mask_secret(token)}"
    return safe


class acmeVoxVoiceConnector(VoiceConnector):
    name = "voice-vendor"

    def __init__(self, http: httpx.AsyncClient | None = None) -> None:
        """``http`` replaces the per-call ``httpx.AsyncClient`` (tests)."""
        self._http = http
        voice = get_settings().voice
        if not voice.acme_vox_api_key:
            logger.warning("acme_VOX_API_KEY not configured in environment")
        if not voice.acme_vox_api_url:
            logger.warning("acme_VOX_API_URL not configured in environment")

    async def create_call(
        self, assistant_config: dict[str, Any], session_id: str, run_id: str
    ) -> VoiceCall:
        voice = get_settings().voice
        api_url = voice.acme_vox_api_url
        api_key = (
            voice.acme_vox_api_key.get_secret_value()
            if voice.acme_vox_api_key is not None
            else None
        )
        logger.info("Creating voice-vendor room")

        # No transformation: voice-vendor takes the config as it is (in place).
        acme_config = assistant_config

        # Add session and run IDs to metadata
        if "metadata" not in acme_config:
            acme_config["metadata"] = {}
        acme_config["metadata"]["session_id"] = session_id
        acme_config["metadata"]["run_id"] = run_id

        try:
            headers = {
                "Content-Type": "application/json",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            request_url = f"{api_url}/api/rooms/create"
            logger.info(f"making request to voice-vendor... api-> {request_url}")
            logger.info(
                "voice-vendor REQUEST: POST %s\n  headers=%s",
                request_url,
                _safe_headers(headers),
            )

            max_retries = 10
            async with self._client() as client:
                for attempt in range(1, max_retries + 1):
                    try:
                        response = await client.post(
                            request_url,
                            headers=headers,
                            json=acme_config,
                            timeout=3,
                        )
                        break  # success — exit retry loop
                    except httpx.TimeoutException:
                        logger.warning(
                            f"voice-vendor request timed out (attempt {attempt}/{max_retries})"
                        )
                        if attempt < max_retries:
                            await asyncio.sleep(1)
                else:
                    raise VoiceConnectorError(
                        f"voice-vendor did not respond after {max_retries} attempts",
                        503,
                    )

            logger.info(
                "voice-vendor RESPONSE: status=%s\n  headers=%s\n  body=%s",
                response.status_code,
                dict(response.headers),
                response.text,
            )

            if not response.is_success:
                logger.error(
                    f"voice-vendor API error: {response.status_code} - {response.text}"
                )
                raise VoiceConnectorError(
                    f"voice-vendor API error: {response.text}", response.status_code
                )

            vox_data = response.json()
            logger.debug("voice-vendor room created successfully")
            logger.debug(f"Room name: {vox_data.get('room_name')}")

            return VoiceCall(
                call_id=vox_data.get("call_id"),
                status="created",
                connection_url=None,  # voice-vendor uses token-based connection
                token=vox_data.get("token"),
                room_name=vox_data.get("room_name"),
                participant_name=vox_data.get("participant_name"),
                expires_at=vox_data.get("expires_at"),
                # Present only when this room-create carried a sim_user block.
                eval_run_id=vox_data.get("eval_run_id"),
                raw=vox_data,
            )

        except httpx.RequestError as e:
            logger.error(f"voice-vendor API request failed: {str(e)}")
            raise VoiceConnectorError(
                f"Failed to connect to voice-vendor service: {str(e)}", 503
            )
        except Exception as e:
            logger.error(f"Error creating voice-vendor room: {str(e)}")
            raise VoiceConnectorError(f"Error creating voice-vendor room: {str(e)}", 500)

    def _client(self):
        if self._http is None:
            return httpx.AsyncClient()
        return _Borrowed(self._http)


class _Borrowed:
    """An injected client used as ``async with`` without closing it."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def __aenter__(self) -> httpx.AsyncClient:
        return self._http

    async def __aexit__(self, *exc: object) -> None:
        return None
