"""The tool agent's chat model and the quirks of the vendor it goes to.

Copied from ``libs/workflow/agent.py`` (``HarnessAgent``'s model handling:
``_build_model``, ``_on_azure``, the ``prompt_cache_key`` and reasoning-history
switches, and ``strip_resource_bound_ids``). Changes: one object per turn,
built from the client's ``LlmGateway``; the agent runtimes ask it for the bound
model, the request's extra kwargs and the history to send. Same requests.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import AIMessage

from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.prompts.base import RenderedPrompt

# The agent's LLM use case (model + params in connectors/llm/models.json; the
# vendor per client in clients/<x>/config.yaml).
AGENT_USE_CASE = "pre_call_agent"
# Optional second use case (a smaller, faster model): when a client's config
# defines it, rounds that only report a tool result go to it (adaptive runtime).
FAST_USE_CASE = "pre_call_agent_fast"

# Content blocks that exist only to carry provider state. They are dropped
# whole: ``reasoning`` is pure metadata, and ``function_call`` is rebuilt by
# langchain from ``tool_calls``.
_DROPPED_BLOCK_TYPES = frozenset({"reasoning", "function_call"})


def strip_resource_bound_ids(messages: list) -> list:
    """Remove Azure-resource-bound item ids from assistant history.

    Every assistant content block the Responses API returns carries an ``id``
    issued by *the specific Azure resource that produced it*::

        reasoning      id='rs_0dfa108aabc6...'
        function_call  id='fc_0dfa108aabc6...'  call_id='call_jzJuu...'
        text           id='msg_0b8809c37159...'

    ``langchain_openai`` echoes all three back on the next call — the text block
    becomes ``{"type": "message", ..., "id": msg_id}``. The client's endpoint is an API
    Management gateway fronting more than one backing resource, so a follow-up
    call can land elsewhere and fail with::

        400 The requested item was created under a different Azure OpenAI
            resource. Use the same resource that created the item to access it.

    Hence the intermittency: a turn with no tool call issues one request and
    re-sends nothing, so only multi-round-trip turns break.

    Two different treatments, because the block types are not equivalent:

    * ``reasoning`` and ``function_call`` are **dropped entirely**. Reasoning is
      metadata, and langchain rebuilds ``function_call`` from ``tool_calls``,
      preserving ``call_id`` (which anchors the ToolMessage) with no server id.
    * Everything else — notably ``text`` — is **kept with its ``id`` removed**.
      Dropping text blocks would erase the assistant's prior answers from the
      conversation. Verified against the live API: the item serialises as
      ``"id": null`` and is accepted.

    Returns new messages; the input list is graph state and must not be mutated.

    Trade-off: the model no longer sees its own earlier reasoning across a tool
    round-trip within a turn. Correctness over continuity — the alternative is
    intermittent hard failures. Callers therefore apply this **only on the Azure
    path** (``AgentModel.history``): direct OpenAI has a single logical
    resource, so ids always resolve and the continuity is worth keeping. This
    function stays environment-free so it can be tested directly.
    """
    cleaned = []
    for msg in messages:
        content = getattr(msg, "content", None)
        if not isinstance(msg, AIMessage) or not isinstance(content, list):
            cleaned.append(msg)
            continue

        kept = []
        for block in content:
            if not isinstance(block, dict):
                kept.append(block)
                continue
            if block.get("type") in _DROPPED_BLOCK_TYPES:
                continue
            kept.append({k: v for k, v in block.items() if k != "id"})

        if kept == content:
            cleaned.append(msg)
            continue

        # Nothing renderable and no tool call to anchor a later tool result:
        # an empty assistant turn only confuses the API.
        if not kept and not msg.tool_calls:
            continue

        cleaned.append(
            AIMessage(
                content=kept,
                tool_calls=msg.tool_calls,
                additional_kwargs=msg.additional_kwargs,
                response_metadata=msg.response_metadata,
                id=msg.id,
                name=msg.name,
            )
        )
    return cleaned


class AgentModel:
    """The agent's model for one turn, through the gateway.

    Vendor, model, params and the Azure backup come from the client's config
    (``pre_call_agent``). The model is built on the first model call, once the
    system prompt it is traced with exists; ``route`` already says where it
    will go.
    """

    def __init__(
        self,
        gateway: LlmGateway,
        use_case: str = AGENT_USE_CASE,
        *,
        reasoning: Optional[dict] = None,
        max_retries: int = 3,
        timeout: Optional[float] = None,
    ) -> None:
        self.timeout = timeout
        self.gateway = gateway
        self.max_retries = max_retries
        self.use_case = use_case
        self.reasoning = reasoning
        self.route = gateway.route(use_case)
        # ``prompt_cache_key`` is an OpenAI Responses-API field; the Azure gateway
        # rejects it ("Unrecognized request argument"). Only forward it on the
        # OpenAI path.
        #
        # Must key off the *configuration*, not the model class: the Azure branch
        # returns a ``ChatOpenAI`` pointed at the gateway's v1 surface, so an
        # ``isinstance(..., AzureChatOpenAI)`` test would report False and start
        # sending the field straight to Azure.
        self.supports_prompt_cache_key = not self.on_azure
        # Reasoning/function_call items carry an id bound to the Azure resource
        # that created them, and the client's gateway fronts several. Only strip
        # them there: on direct OpenAI there is one logical resource, the id
        # always resolves, and stripping would give up cross-round-trip reasoning
        # continuity for nothing. See strip_resource_bound_ids.
        self.strips_reasoning_history = self.on_azure

    @property
    def fast(self) -> Optional["AgentModel"]:
        """The fast variant of this model, or ``None`` when the deployment
        does not define ``pre_call_agent_fast`` (then every round uses this
        model, as before)."""
        if self.use_case == FAST_USE_CASE:
            return None
        if not hasattr(self, "_fast"):
            try:
                self._fast: Optional[AgentModel] = AgentModel(
                    self.gateway, FAST_USE_CASE, reasoning=self.reasoning
                )
            except Exception:  # not configured
                self._fast = None
        return self._fast

    @property
    def on_azure(self) -> bool:
        """True when the agent's requests go to the Azure gateway.

        Used instead of ``isinstance(model, AzureChatOpenAI)``: the Azure path
        builds a ``ChatOpenAI`` pointed at the gateway's v1 surface, so the type
        does not identify the provider. Same answer as the old env check (both
        Azure variables set), since the agent's use case is on Azure for every
        client and the plug exists only when both are set.
        """
        return self.route.connector.name == "azure_openai"

    def chat_model(self, prompt: RenderedPrompt) -> Any:
        """The (unbound) chat model, with the old agent's request options
        (Responses API, reasoning, 3 retries)."""
        prompted = self.gateway.agent_model(
            self.use_case,
            prompt,
            reasoning=self.reasoning,
            output_version="responses/v1",
            max_retries=self.max_retries,
            **({"timeout": self.timeout} if self.timeout else {}),
        )
        return prompted.model

    def build(self, prompt: RenderedPrompt, tools: list) -> Any:
        """The tool-bound chat model for this run."""
        return self.chat_model(prompt).bind_tools(tools)

    def request_kwargs(self, cache_key: str) -> dict:
        """Extra kwargs for each model call (the prompt-cache key, off Azure)."""
        return {"prompt_cache_key": cache_key} if self.supports_prompt_cache_key else {}

    def history(self, messages: list) -> list:
        """The history to send: Azure-bound ids stripped on the Azure path."""
        return (
            strip_resource_bound_ids(messages)
            if self.strips_reasoning_history
            else messages
        )


__all__ = ["AGENT_USE_CASE", "AgentModel", "strip_resource_bound_ids"]
