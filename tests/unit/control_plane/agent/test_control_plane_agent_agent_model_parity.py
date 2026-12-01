"""The agent's model through the gateway equals the old ``_build_chat_model``.

For each client (J&J, Gene) with the Azure variables set and unset, the model
``connectors.llm.AgentModel.chat_model`` builds (before binding tools) must send the same
requests as the old ``libs.workflow.agent._build_chat_model``: same class,
model name, base URL, api-version query, headers, reasoning, output shape,
retries and fallback chain. The vendor comes from ``clients/<x>/config.yaml``
(``connectors.llm`` + ``llm_use_cases``); the old code chose it from the
environment for every client.
"""

import pytest

from control_plane.config import load_settings
from control_plane.connectors.llm import AGENT_USE_CASE, AgentModel, LlmGateway
from control_plane.prompts.base import RenderedPrompt
from control_plane.tenancy.services.client_config import load_client_config
from libs.workflow import agent as old_agent

REASONING = {"effort": "low", "summary": "auto"}
PROMPT = RenderedPrompt(text="system", variant="pre_call")
ENDPOINTS = [
    "https://gw.example.com/openai-gpt-5/openai/deployments/gpt-5.2"
    "/chat/completions?api-version=2025-04-01-preview",
    "https://gw.example.com/prod",  # names no deployment
]


def _shape(model):
    def one(m):
        return {
            "class": type(m).__name__,
            "model": m.model_name,
            "base_url": str(m.root_client.base_url),
            "query": m.default_query,
            "api_key_header": (m.default_headers or {}).get("api-key"),
            "reasoning": m.reasoning,
            "output_version": m.output_version,
            "max_retries": m.max_retries,
        }

    runnable = getattr(model, "runnable", model)
    fallbacks = getattr(model, "fallbacks", [])
    return one(runnable), [one(f) for f in fallbacks]


def _new(tenant):
    gateway = LlmGateway.for_client(load_client_config(tenant), load_settings())
    return AgentModel(gateway, AGENT_USE_CASE, reasoning=REASONING).chat_model(PROMPT)


@pytest.mark.parametrize("tenant", ["clienta", "gene"])
@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_with_azure_variables(monkeypatch, tenant, endpoint):
    monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", endpoint)
    monkeypatch.setenv("OPENAI_KEY_GPT", "az-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-key")
    old = old_agent._build_chat_model("chat", REASONING, tenant)
    assert _shape(_new(tenant)) == _shape(old)


@pytest.mark.parametrize("tenant", ["clienta", "gene"])
def test_without_azure_variables(monkeypatch, tenant):
    monkeypatch.delenv("OPENAI_ENDPOINT_GPT_5_2", raising=False)
    monkeypatch.delenv("OPENAI_KEY_GPT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-key")
    old = old_agent._build_chat_model("chat", REASONING, tenant)
    assert _shape(_new(tenant)) == _shape(old)


@pytest.mark.parametrize("tenant", ["clienta", "gene"])
@pytest.mark.parametrize(
    ("endpoint", "key", "azure"),
    [(ENDPOINTS[0], "k", True), (ENDPOINTS[0], "", False), ("", "k", False)],
)
def test_azure_gate_equals_the_old_env_check(monkeypatch, tenant, endpoint, key, azure):
    monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", endpoint)
    monkeypatch.setenv("OPENAI_KEY_GPT", key)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-key")
    gateway = LlmGateway.for_client(load_client_config(tenant), load_settings())
    route = gateway.route(AGENT_USE_CASE)
    assert (route.connector.name == "azure_openai") is old_agent._azure_configured()
    assert old_agent._azure_configured() is azure
