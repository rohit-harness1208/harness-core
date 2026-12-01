"""The LLM socket: the ways Harness talks to a model vendor.

``LlmConnector`` is the base class every vendor plug fills in: a raw SDK
client (sync and async), a LangChain chat model, and a LangChain model that can
reach the Responses API. Adding a vendor is one subclass plus one entry in
``connectors/registry.py``; a client's own model service subclasses this from
``control_plane.sdk`` in ``clients/<x>/connectors/``.

Plugs only build clients. Which model a use case calls, the fallback and the
tracing are the gateway's job (``gateway.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from control_plane.config import LlmSettings


class LlmNotConfigured(RuntimeError):
    """The vendor's keys or endpoint are not set for this deployment."""


class LlmConnector(ABC):
    """A model vendor (OpenAI, Azure OpenAI, ...)."""

    #: The name client config uses for this vendor.
    name: ClassVar[str] = ""
    #: True when Responses-API chat models fall back to a vendor-pinned model
    #: (``responses_backup_model()``, else the use case's fallback model) with
    #: no params, instead of the use case's own fallback.
    pins_responses_backup: ClassVar[bool] = False

    @classmethod
    @abstractmethod
    def from_settings(cls, settings: LlmSettings) -> LlmConnector:
        """Build the plug from settings; ``LlmNotConfigured`` when it can't be."""

    @abstractmethod
    def client(self, **kwargs: Any) -> Any:
        """A synchronous SDK client."""

    @abstractmethod
    def async_client(self, **kwargs: Any) -> Any:
        """An asynchronous SDK client."""

    @abstractmethod
    def chat_model(self, model: str, **params: Any) -> Any:
        """A LangChain chat model for ``model`` (Chat Completions)."""

    @abstractmethod
    def responses_chat_model(self, model: str, **params: Any) -> Any:
        """A LangChain chat model that reaches the Responses API."""

    def responses_backup_model(self) -> str | None:
        """The model a vendor pins as the backup for Responses-API chat models
        (see ``pins_responses_backup``), or None."""
        return None
