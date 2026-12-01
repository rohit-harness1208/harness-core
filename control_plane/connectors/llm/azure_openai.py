"""Azure OpenAI behind the client's API Management gateway.

The configured endpoint is a full operation URL, e.g.
``https://<gw>/openai-gpt-5/openai/deployments/gpt-5.2/chat/completions?...``.
The base must keep the gateway's product prefix (``/openai-gpt-5``), so it is
split on ``/openai/deployments/``; scheme+host alone drops the prefix and every
request 404s. On Azure a model name is a deployment name.

Copied from the old call sites (``libs/workflow/agent.py``
``_azure_base_and_deployment`` / ``_build_chat_model`` and the
``AzureOpenAI``/``AzureChatOpenAI`` setups copied into the client code).
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

import langchain_openai

import openai
from control_plane.config import LlmSettings
from control_plane.connectors.llm.base import LlmConnector, LlmNotConfigured
from control_plane.connectors.llm.capabilities import adapt_params

API_VERSION = "2025-04-01-preview"
# The gateway serves the Responses API only on its ``v1`` surface, and only
# with this api-version. Measured in-pod (2026-08-12), deployment gpt-5.2:
#   * classic ``/openai/responses`` -> 404 on every api_version
#   * v1 ``/openai/v1/responses`` + "preview" -> 200
#   * v1 + any dated api_version -> 400 "API version not supported"
# ``AzureChatOpenAI`` cannot reach it (it has no v1 mode), hence a
# ``ChatOpenAI`` pointed at the v1 base carrying the gateway's ``api-key``.
V1_API_VERSION = "preview"


def split_endpoint(endpoint: str) -> tuple[str, str | None]:
    """The base URL and the deployment the URL names (None when it names none)."""
    if "/openai/deployments/" in endpoint:
        base, tail = endpoint.split("/openai/deployments/", 1)
        deployment = tail.split("/", 1)[0].split("?", 1)[0]
        return base, deployment or None
    return endpoint, None


class AzureOpenAiLlmConnector(LlmConnector):
    name = "azure_openai"
    pins_responses_backup = True

    def __init__(self, api_key: str, endpoint: str) -> None:
        self.api_key = api_key
        self.base_url, self.url_deployment = split_endpoint(endpoint)

    @classmethod
    def from_settings(cls, settings: LlmSettings) -> AzureOpenAiLlmConnector:
        key, endpoint = settings.azure_chat_api_key, settings.azure_chat_endpoint
        if not (key and endpoint):
            raise LlmNotConfigured("OPENAI_ENDPOINT_GPT_5_2 or OPENAI_KEY_GPT not set")
        return cls(key.get_secret_value(), endpoint)

    def _azure(self) -> dict[str, Any]:
        return {
            "api_key": self.api_key,
            "azure_endpoint": self.base_url,
            "api_version": API_VERSION,
        }

    def client(self, **kwargs: Any) -> Any:
        return openai.AzureOpenAI(**{**self._azure(), **kwargs})

    def async_client(self, **kwargs: Any) -> Any:
        return openai.AsyncAzureOpenAI(**{**self._azure(), **kwargs})

    def chat_model(self, model: str, **params: Any) -> Any:
        return langchain_openai.AzureChatOpenAI(
            **self._azure(), azure_deployment=model, **adapt_params(model, params)
        )

    def responses_chat_model(self, model: str, **params: Any) -> Any:
        return langchain_openai.ChatOpenAI(
            api_key=self.api_key,
            base_url=f"{self.base_url.rstrip('/')}/openai/v1/",
            default_query={"api-version": V1_API_VERSION},
            default_headers={"api-key": self.api_key},
            model=model,
            **adapt_params(model, params),
        )

    @staticmethod
    def embeddings_client(url: str, api_key: str, model: str) -> tuple[Any, str]:
        """``(AzureOpenAI client, deployment)`` for an embeddings URL.

        The URL may carry a literal ``{model_name}`` placeholder (replaced with
        ``model``) and must name ``/openai/deployments/<name>/``; its
        ``api-version`` query (default ``2024-02-01``) is the client's. Copied
        from the old IVIS tool's ``_get_embeddings_client_and_model``, unchanged.
        """
        url = url.replace("{model_name}", model)
        if "/openai/deployments/" not in url:
            raise ValueError(
                "OPENAI_EMBEDDINGS_URL must contain /openai/deployments/<name>/"
            )
        parsed = urlparse(url)
        api_version = parse_qs(parsed.query).get("api-version", ["2024-02-01"])[0]
        before, after = parsed.path.split("/openai/deployments/", 1)
        deployment = after.split("/", 1)[0]
        azure_endpoint = f"{parsed.scheme}://{parsed.netloc}{before}"
        client = openai.AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        return client, deployment

    def responses_backup_model(self) -> str | None:
        """The deployment the endpoint URL names: the agent's backup on Azure."""
        return self.url_deployment
