"""Find a connector plug by name: ``registry.crm("crm")``, ``registry.voice("vapi")``.

``registry.llm("azure_openai")`` works the same way.

Callers pass the vendor name (from client config or the request); the registry
never reads configuration itself. Each lookup returns the plug class, which the
caller builds with its own arguments (credentials, clients).

Only kinds with a real choice of vendor are here. Single-vendor plugs (alerts,
storage, notification channels) are imported directly.
"""

from __future__ import annotations

from typing import TypeVar

from control_plane.connectors.crm.base import CrmConnector
from control_plane.connectors.crm.crm import CrmCrmConnector
from control_plane.connectors.identity.azure_ad import AzureAdConnector
from control_plane.connectors.identity.base import IdentityConnector
from control_plane.connectors.identity.cognito import CognitoConnector
from control_plane.connectors.llm.azure_openai import AzureOpenAiLlmConnector
from control_plane.connectors.llm.base import LlmConnector
from control_plane.connectors.llm.openai import OpenAiLlmConnector
from control_plane.connectors.voice.base import VoiceConnector
from control_plane.connectors.voice.gpt_live import GptLiveVoiceConnector
from control_plane.connectors.voice.acme_vox import acmeVoxVoiceConnector
from control_plane.connectors.voice.vapi import VapiVoiceConnector

T = TypeVar("T")


class UnknownConnector(LookupError):
    """No plug of this kind is registered under the given name."""


_CRM: dict[str, type[CrmConnector]] = {"crm": CrmCrmConnector}
_VOICE: dict[str, type[VoiceConnector]] = {
    "vapi": VapiVoiceConnector,
    "voice-vendor": acmeVoxVoiceConnector,
    "gpt_live": GptLiveVoiceConnector,
}
_IDENTITY: dict[str, type[IdentityConnector]] = {
    "cognito": CognitoConnector,
    "aad": AzureAdConnector,
}
_LLM: dict[str, type[LlmConnector]] = {
    "openai": OpenAiLlmConnector,
    "azure_openai": AzureOpenAiLlmConnector,
}


def _lookup(kind: str, plugs: dict[str, type[T]], name: str) -> type[T]:
    plug = plugs.get((name or "").strip().lower())
    if plug is None:
        raise UnknownConnector(
            f"Unknown {kind} connector {name!r}; known: {', '.join(sorted(plugs))}"
        )
    return plug


def crm(name: str) -> type[CrmConnector]:
    return _lookup("crm", _CRM, name)


def voice(name: str) -> type[VoiceConnector]:
    return _lookup("voice", _VOICE, name)


def identity(name: str) -> type[IdentityConnector]:
    return _lookup("identity", _IDENTITY, name)


def llm(name: str) -> type[LlmConnector]:
    return _lookup("llm", _LLM, name)
