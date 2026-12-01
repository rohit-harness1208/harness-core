"""Public OpenAI (api.openai.com)."""

from __future__ import annotations

from typing import Any

import langchain_openai

import openai
from control_plane.config import LlmSettings
from control_plane.connectors.llm.base import LlmConnector
from control_plane.connectors.llm.capabilities import adapt_params


class OpenAiLlmConnector(LlmConnector):
    name = "openai"

    def __init__(self, api_key: str | None = None) -> None:
        # None leaves the SDKs to read OPENAI_API_KEY themselves, as the old
        # call sites that built ``OpenAI()`` with no key did.
        self.api_key = api_key

    @classmethod
    def from_settings(cls, settings: LlmSettings) -> OpenAiLlmConnector:
        key = settings.openai_api_key
        return cls(key.get_secret_value() if key else None)

    def _key(self) -> dict[str, Any]:
        return {"api_key": self.api_key} if self.api_key is not None else {}

    def client(self, **kwargs: Any) -> Any:
        return openai.OpenAI(**{**self._key(), **kwargs})

    def async_client(self, **kwargs: Any) -> Any:
        return openai.AsyncOpenAI(**{**self._key(), **kwargs})

    def chat_model(self, model: str, **params: Any) -> Any:
        return langchain_openai.ChatOpenAI(
            model=model, **self._key(), **adapt_params(model, params)
        )

    def responses_chat_model(self, model: str, **params: Any) -> Any:
        return langchain_openai.ChatOpenAI(
            model=model, **self._key(), **adapt_params(model, params)
        )
