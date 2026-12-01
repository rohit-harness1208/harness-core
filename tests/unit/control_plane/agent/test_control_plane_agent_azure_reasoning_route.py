"""Copied from ``tests/unit/workflow/test_azure_reasoning_route.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""Azure reasoning route: model wiring, prompt-cache gating, summary parsing."""

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_openai import AzureChatOpenAI

from control_plane.agent.streaming import StreamFormatter, reasoning_summary_text
from control_plane.config import load_settings
from control_plane.connectors.llm import AGENT_USE_CASE, AgentModel, LlmGateway
from control_plane.prompts.base import RenderedPrompt
from control_plane.tenancy.services.client_config import load_client_config

REASONING = {"effort": "low", "summary": "auto"}
PROMPT = RenderedPrompt(text="system", variant="clienta.pre_call.default")


def _gateway(tenant: str = "clienta") -> LlmGateway:
    return LlmGateway.for_client(load_client_config(tenant), load_settings())


def _build_chat_model(tenant, reasoning):
    """The agent's model as ``AgentModel.chat_model`` builds it (before binding
    tools): the gateway's ``agent_model`` with the old options. The old
    ``_build_chat_model`` took the tenant and reasoning the same way."""
    return AgentModel(_gateway(tenant), AGENT_USE_CASE, reasoning=reasoning).chat_model(
        PROMPT
    )


def _azure_configured(tenant: str = "clienta") -> bool:
    """``AgentModel.on_azure``: where the agent's route goes."""
    return AgentModel(_gateway(tenant), AGENT_USE_CASE).on_azure


# The real shape: an API Management gateway with a product prefix before the
# Azure path, and the deployment embedded in that path.
AZURE_ENDPOINT = (
    "https://gw.example.com/openai-gpt-5/openai/deployments/gpt-5.2"
    "/chat/completions?api-version=2025-04-01-preview"
)


@pytest.fixture
def azure_env(monkeypatch):
    monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", AZURE_ENDPOINT)
    monkeypatch.setenv("OPENAI_KEY_GPT", "fake-azure-key")


@pytest.fixture
def openai_env(monkeypatch):
    monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", "")
    monkeypatch.setenv("OPENAI_KEY_GPT", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")


class TestAzureReasoningWiring:
    """Azure used to be built without ``reasoning`` or ``output_version``, so it
    answered over Chat Completions: no reasoning summary, and plain-string
    content that ``StreamFormatter.classify`` cannot read as reasoning.

    Measured in-pod against ClientA dev 2026-08-12: the gateway serves Responses only
    on its ``v1`` surface with ``api-version=preview``. The classic
    ``/openai/responses`` path 404s on every api_version, and ``AzureChatOpenAI``
    can only ever build that classic path — hence a ``ChatOpenAI`` here.
    """

    def test_azure_reaches_the_v1_responses_route(self, azure_env):
        """The one URL proven to work. If this drifts, reasoning silently dies."""
        model = _build_chat_model("clienta", REASONING)
        url = str(model.root_client._prepare_url("/responses"))
        assert url == "https://gw.example.com/openai-gpt-5/openai/v1/responses"

    def test_azure_keeps_the_gateway_path_prefix(self, azure_env):
        """Deriving the base from scheme+host drops ``/openai-gpt-5`` and every
        request 404s — the bug that made the first probe unreadable."""
        model = _build_chat_model("clienta", REASONING)
        assert "/openai-gpt-5/" in str(model.root_client.base_url)

    def test_azure_pins_the_preview_api_version(self, azure_env):
        """Dated api_versions return 400 'API version not supported' on v1."""
        model = _build_chat_model("clienta", REASONING)
        assert model.default_query == {"api-version": "preview"}

    def test_azure_sends_the_gateway_api_key_header(self, azure_env):
        model = _build_chat_model("clienta", REASONING)
        assert model.default_headers.get("api-key") == "fake-azure-key"

    def test_azure_deployment_is_the_configured_model(self, azure_env):
        """``pre_call_agent`` in llm_models.json is gpt-5.5; the deployment the
        endpoint names (gpt-5.2) is its fallback."""
        llm = _build_chat_model("clienta", REASONING)
        assert llm.model_name == "gpt-5.5"
        assert llm.fallbacks[0].model_name == "gpt-5.2"

    def test_azure_fallback_when_absent_from_endpoint(self, monkeypatch):
        """No deployment in the URL: the configured fallback (gpt-5.2) is used."""
        monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", "https://gw.example.com/prod")
        monkeypatch.setenv("OPENAI_KEY_GPT", "k")
        llm = _build_chat_model("clienta", REASONING)
        assert llm.model_name == "gpt-5.5"
        assert llm.fallbacks[0].model_name == "gpt-5.2"

    def test_azure_is_not_built_as_azure_chat_openai(self, azure_env):
        """AzureChatOpenAI cannot reach the v1 surface, so it must not be used."""
        assert not isinstance(_build_chat_model("clienta", REASONING), AzureChatOpenAI)

    def test_azure_receives_the_reasoning_config(self, azure_env):
        model = _build_chat_model("clienta", REASONING)
        assert model.reasoning == REASONING

    def test_azure_uses_the_responses_output_shape(self, azure_env):
        """``_classify_chunk`` only recognises reasoning in list-shaped content,
        which is what ``responses/v1`` produces."""
        assert _build_chat_model("clienta", REASONING).output_version == "responses/v1"

    def test_openai_branch_still_receives_reasoning(self, openai_env):
        model = _build_chat_model("clienta", REASONING)
        assert not isinstance(model, AzureChatOpenAI)
        assert model.reasoning == REASONING
        assert model.output_version == "responses/v1"

    def test_both_branches_agree_on_reasoning_config(self, monkeypatch):
        """A tenant must not silently lose reasoning by being pointed at Azure."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
        monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", "")
        monkeypatch.setenv("OPENAI_KEY_GPT", "")
        direct = _build_chat_model("clienta", REASONING)

        monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", "https://x.openai.azure.com/")
        monkeypatch.setenv("OPENAI_KEY_GPT", "k")
        azure = _build_chat_model("clienta", REASONING)

        assert direct.reasoning == azure.reasoning
        assert direct.output_version == azure.output_version


class TestPromptCacheKeyGating:
    """``prompt_cache_key`` must never reach the Azure gateway — it rejects it
    with "Unrecognized request argument".

    This used to be gated on ``isinstance(model, AzureChatOpenAI)``. Now that the
    Azure branch returns a ``ChatOpenAI``, that test would report False and start
    sending the field to Azure on every turn — a silent break introduced by the
    fix itself. The gate is therefore on configuration, not model class.
    """

    def test_azure_config_disables_prompt_cache_key(self, azure_env):
        assert _azure_configured() is True

    def test_openai_config_enables_prompt_cache_key(self, openai_env):
        assert _azure_configured() is False

    def test_partial_azure_config_is_not_treated_as_azure(self, monkeypatch):
        """Endpoint without key (or vice versa) falls through to OpenAI, matching
        ``_build_chat_model``'s own ``endpoint and azure_key`` condition."""
        monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", AZURE_ENDPOINT)
        monkeypatch.setenv("OPENAI_KEY_GPT", "")
        assert _azure_configured() is False

        monkeypatch.setenv("OPENAI_ENDPOINT_GPT_5_2", "")
        monkeypatch.setenv("OPENAI_KEY_GPT", "k")
        assert _azure_configured() is False

    def test_gate_agrees_with_which_branch_is_built(self, azure_env):
        """The two must not diverge: if Azure is configured the model is the v1
        ChatOpenAI, and the cache key must be suppressed for it."""
        model = _build_chat_model("clienta", REASONING)
        assert "/openai/v1/" in str(model.root_client.base_url)
        assert _azure_configured() is True


class TestReasoningSummaryText:
    """``reasoning_summary_text`` must be truthy exactly when the FE has
    something to render, since it reads the same path the FE does:
    ``message.data.content[0].summary``. Polaris uses it to populate
    ``reasoning_text``, which previously held the ``repr`` of the summary dict.

    Chunk shapes mirror langchain-openai's Responses translation: a summary
    block opens with ``text: ""`` (``reasoning_summary_part.added``) before any
    real token arrives, and the token deltas that follow carry no ``id``.
    """

    def test_joins_multiple_summary_parts(self):
        event = {
            "message": {
                "data": {
                    "content": [
                        {
                            "type": "reasoning",
                            "summary": [
                                {"type": "summary_text", "text": "Weighing "},
                                {"type": "summary_text", "text": "options"},
                            ],
                        }
                    ]
                }
            }
        }
        assert reasoning_summary_text(event) == "Weighing options"

    def test_returns_the_text_not_the_repr_of_the_part(self):
        """Guards the bug this replaced, which ``str()``-ed the summary dict and
        yielded "{'index': 0, 'type': 'summary_text', ...}"."""
        event = {
            "message": {
                "data": {
                    "content": [
                        {
                            "type": "reasoning",
                            "summary": [
                                {"index": 0, "type": "summary_text", "text": "hi"}
                            ],
                        }
                    ]
                }
            }
        }
        result = reasoning_summary_text(event)
        assert result == "hi"
        assert "summary_text" not in result

    @pytest.mark.parametrize(
        "event",
        [
            {},
            {"message": None},
            {"message": {"data": {}}},
            {"message": {"data": {"content": None}}},
            {"message": {"data": {"content": []}}},
            {"message": {"data": {"content": ["not-a-dict"]}}},
            {"message": {"data": {"content": [{"type": "reasoning"}]}}},
            {"message": {"data": {"content": [{"summary": "not-a-list"}]}}},
            {"message": {"data": {"content": [{"summary": ["not-a-dict"]}]}}},
        ],
        ids=[
            "empty",
            "null-message",
            "no-content",
            "null-content",
            "empty-content",
            "content-not-dict",
            "no-summary",
            "summary-not-list",
            "summary-part-not-dict",
        ],
    )
    def test_malformed_shapes_return_empty_not_raise(self, event):
        """This runs inside the streaming hot loop — a raise here would abort a
        live turn mid-answer."""
        assert reasoning_summary_text(event) == ""

    @staticmethod
    def _make_stub():
        """The run's stream formatter (keeps the open reasoning block's id)."""
        return StreamFormatter("run-1")

    def _event(self, content, stub=None):
        chunk = AIMessageChunk(content=content)
        stub = stub or self._make_stub()
        return stub.format(chunk), stub

    def test_block_open_with_no_summary_is_reasoning_start(self):
        event, _ = self._event(
            [{"type": "reasoning", "id": "rs_1", "summary": [], "index": 0}]
        )
        assert event["event_type"] == "reasoning_start"

    def test_empty_text_delta_is_not_counted_as_a_token(self):
        event, _ = self._event(
            [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "index": 0,
                    "summary": [{"index": 0, "type": "summary_text", "text": ""}],
                }
            ]
        )
        assert event["event_type"] == "reasoning_delta"
        assert not reasoning_summary_text(event)

    def test_real_token_delta_is_counted(self):
        event, _ = self._event(
            [
                {
                    "type": "reasoning",
                    "index": 0,
                    "summary": [
                        {"index": 0, "type": "summary_text", "text": "Weighing options"}
                    ],
                }
            ]
        )
        assert event["event_type"] == "reasoning_delta"
        assert reasoning_summary_text(event) == "Weighing options"

    def test_idless_delta_inherits_the_open_blocks_id(self):
        """Token deltas omit ``id``; without the fallback the FE loses its
        accumulation key and cannot group the tokens into one line."""
        stub = self._make_stub()
        self._event(
            [
                {
                    "type": "reasoning",
                    "id": "rs_42",
                    "index": 0,
                    "summary": [{"index": 0, "type": "summary_text", "text": ""}],
                }
            ],
            stub=stub,
        )
        event, _ = self._event(
            [
                {
                    "type": "reasoning",
                    "index": 0,
                    "summary": [{"index": 0, "type": "summary_text", "text": "next"}],
                }
            ],
            stub=stub,
        )
        assert event["accumulation_key"] == "rs_42"
