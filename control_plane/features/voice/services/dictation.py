"""Speech-to-text for the chat composer's dictate button.

The frontend records a short clip (MediaRecorder: webm/opus on Chrome, mp4/aac
on Safari / iOS WKWebView) and posts the raw bytes here; we return plain text
that drops into the textarea. Azure is preferred when configured; otherwise
public OpenAI provides a fallback. Both providers use the same
tenant vocabulary as the voice-call transcriber.

Copied from ``dictation/services/dictation_service.py`` (the client part).
Changes: the providers are the transcription connector
(``connectors/llm/transcription.py``, same order and requests); the fallback
tenant is the deployment's (Settings) instead of a raw ``TENANT_NAME`` read.
The client's keyterms and spelling rules still come from the old client
registry (phase 10).
"""

import re
from typing import List, Optional

from libs.logging.logging import get_logger

from control_plane.connectors.llm.transcription import (
    Transcriber,
    TranscriptionError,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class DictationError(Exception):
    """Every configured provider failed to transcribe the clip."""


def _tenant_keyterms(tenant_id: Optional[str]) -> List[str]:
    """Best-effort tenant keyterms; dictation still works without them."""
    if not tenant_id:
        return []
    try:
        from control_plane.features.voice.extension_points import VoiceAgentConfig
        from control_plane.tenancy import client_extensions

        return list(
            client_extensions(tenant_id)
            .get(VoiceAgentConfig)
            .get_dictation_keyterms(tenant_id)
        )
    except Exception as exc:
        logger.warning(f"dictation: no keyterms for tenant={tenant_id}: {exc}")
        return []


def _correct_tenant_spelling(text: str, tenant_id: Optional[str]) -> str:
    if not tenant_id:
        return text
    try:
        from control_plane.tenancy import TextNormalizer, client_extensions

        rules = (
            client_extensions(tenant_id)
            .get(TextNormalizer)
            .get_dictation_replacements(tenant_id)
        )
        corrected = text
        for pattern, replacement, flags in rules:
            corrected = re.sub(pattern, replacement, corrected, flags=flags)
        return corrected
    except Exception:
        logger.warning("dictation: tenant spelling rules unavailable")
        return text


def _transcriber() -> Transcriber:
    """Seam for tests."""
    return Transcriber()


async def transcribe(
    audio: bytes, content_type: str, tenant_id: Optional[str] = None
) -> str:
    """Transcribe a clip, trying Azure, then public OpenAI."""
    tenant_id = tenant_id or tenant_key()
    keyterms = _tenant_keyterms(tenant_id)
    try:
        text = await _transcriber().transcribe(audio, content_type, keyterms)
    except TranscriptionError as exc:
        raise DictationError(str(exc)) from exc.__cause__
    return _correct_tenant_spelling(text, tenant_id)
