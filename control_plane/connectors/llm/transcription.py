"""Speech-to-text: Azure when configured, else public OpenAI.

Copied from ``dictation/services/dictation_service.py`` (the provider part).
Changes:

- Settings instead of env reads, every one raw as the old ``os.getenv`` (a
  placeholder counts as set, a blank as unset): ``LlmSettings``' transcription
  fields and ``transcribe_openai_api_key`` (OPENAI_API_KEY).
- The client's vocabulary (keyterms) is passed in and its spelling rules are
  applied by the caller (``features.voice``): this connector knows no client.
- ``TranscriptionError`` replaces ``DictationError``; the order (Azure, then
  public OpenAI), the requests and the log lines are the old ones.
"""

from __future__ import annotations

from typing import Any, List, Optional
from urllib.parse import parse_qs, unquote, urlsplit

from libs.logging.logging import get_logger

from control_plane.config import LlmSettings, get_settings

logger = get_logger(__name__)

OPENAI_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"
AZURE_API_VERSION = "2025-04-01-preview"
REQUEST_TIMEOUT_SECONDS = 30.0

# OpenAI infers the container from the upload's file name, not its MIME type.
_EXTENSION_BY_MIME = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/mp4": "mp4",
    "video/mp4": "mp4",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "m4a",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}


class TranscriptionError(Exception):
    """Every configured provider failed to transcribe the clip."""


def base_mime_type(content_type: Optional[str]) -> str:
    """'audio/webm;codecs=opus' -> 'audio/webm'."""
    return (content_type or "").split(";", 1)[0].strip().lower()


def is_supported_mime_type(content_type: Optional[str]) -> bool:
    return base_mime_type(content_type) in _EXTENSION_BY_MIME


def _secret(value: Any) -> Optional[str]:
    return value.get_secret_value() if value is not None else None


def azure_transcription_config(llm: LlmSettings) -> Optional[dict]:
    """Reuse the Azure resource/key, but never its chat deployment."""
    voice_endpoint = llm.voice_model_endpoint
    voice_key = _secret(llm.voice_model_api_key)
    if voice_endpoint or voice_key:
        # The audio gateway is a separate product/key from the chat gateway.
        # Never send a chat key to it or the voice key to a different resource.
        if not voice_endpoint or not voice_key:
            return None
        api_key = voice_key
        transcription_endpoint = (
            voice_endpoint.replace("{model_name}", "gpt-4o-mini-transcribe-global")
            .replace("{speech|transcriptions}", "transcriptions")
            .replace("{api_version}", AZURE_API_VERSION)
        )
    else:
        api_key = _secret(llm.azure_openai_api_key) or _secret(llm.azure_chat_api_key)
        transcription_endpoint = llm.transcribe_endpoint
    endpoint = (
        transcription_endpoint or llm.azure_openai_endpoint or llm.azure_chat_endpoint
    )
    if not api_key or not endpoint:
        return None

    parsed = urlsplit(endpoint)
    resource_path = parsed.path.split("/openai/")[0].rstrip("/")
    deployment = None if voice_endpoint else llm.azure_transcribe_deployment
    if not deployment and transcription_endpoint:
        # A dedicated audio URL can name a custom Azure deployment.
        _, separator, suffix = parsed.path.partition("/openai/deployments/")
        if separator:
            deployment = unquote(suffix.split("/", 1)[0])
    endpoint_version = (
        parse_qs(parsed.query).get("api-version", [None])[0]
        if transcription_endpoint
        else None
    )
    return {
        "api_key": api_key,
        "azure_endpoint": f"{parsed.scheme}://{parsed.netloc}{resource_path}",
        "api_version": (
            (None if voice_endpoint else llm.azure_openai_api_version)
            or endpoint_version
            or AZURE_API_VERSION
        ),
        "deployment": deployment
        or (
            "gpt-4o-mini-transcribe-global"
            if voice_endpoint
            else OPENAI_TRANSCRIBE_MODEL
        ),
    }


async def _transcribe_with_client(
    client, model: str, audio: bytes, content_type: str, keyterms: List[str]
) -> str:
    mime = base_mime_type(content_type)
    filename = f"dictation.{_EXTENSION_BY_MIME.get(mime, 'webm')}"
    kwargs = {}
    if keyterms:
        kwargs["prompt"] = (
            "Use the following spellings for matching spoken terms. "
            "Do not add terms that were not spoken. Vocabulary: " + ", ".join(keyterms)
        )
    result = await client.audio.transcriptions.create(
        model=model,
        file=(filename, audio, mime),
        response_format="json",
        **kwargs,
    )
    # Keep compatibility with gateways returning plain text despite JSON mode.
    return result if isinstance(result, str) else getattr(result, "text", "")


class Transcriber:
    """Transcribe a clip with the first configured provider that succeeds."""

    def __init__(self, llm: Optional[LlmSettings] = None) -> None:
        self._llm = llm

    @property
    def llm(self) -> LlmSettings:
        return self._llm if self._llm is not None else get_settings().llm

    async def _transcribe_openai(
        self, audio: bytes, content_type: str, keyterms: List[str], api_key: str
    ) -> str:
        from openai import AsyncOpenAI

        async with AsyncOpenAI(
            api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS
        ) as client:
            return await _transcribe_with_client(
                client,
                OPENAI_TRANSCRIBE_MODEL,
                audio,
                content_type,
                keyterms,
            )

    async def _transcribe_azure(
        self, audio: bytes, content_type: str, keyterms: List[str], api_key: str
    ) -> str:
        from openai import AsyncAzureOpenAI

        config = azure_transcription_config(self.llm)
        if config is None:
            raise TranscriptionError(
                "Azure speech-to-text endpoint/key is not configured"
            )
        async with AsyncAzureOpenAI(
            api_key=api_key,
            azure_endpoint=config["azure_endpoint"],
            api_version=config["api_version"],
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as client:
            return await _transcribe_with_client(
                client, config["deployment"], audio, content_type, keyterms
            )

    async def transcribe(
        self, audio: bytes, content_type: str, keyterms: List[str]
    ) -> str:
        """Transcribe a clip, trying Azure, then public OpenAI."""
        azure_config = azure_transcription_config(self.llm)
        providers = [
            (
                "azure",
                azure_config["api_key"] if azure_config else None,
                self._transcribe_azure,
            ),
            (
                "openai",
                _secret(self.llm.transcribe_openai_api_key),
                self._transcribe_openai,
            ),
        ]
        last_error: Optional[Exception] = None
        for name, api_key, run in providers:
            if not api_key:
                continue
            try:
                text = (await run(audio, content_type, keyterms, api_key)).strip()
                logger.info(
                    f"dictation: provider={name} bytes={len(audio)} chars={len(text)}"
                )
                return text
            except Exception as exc:
                last_error = exc
                logger.warning(f"dictation: provider={name} failed: {exc}")
        if last_error is None:
            raise TranscriptionError("No speech-to-text provider is configured")
        raise TranscriptionError("Transcription failed") from last_error


__all__ = [
    "Transcriber",
    "TranscriptionError",
    "azure_transcription_config",
    "base_mime_type",
    "is_supported_mime_type",
]
