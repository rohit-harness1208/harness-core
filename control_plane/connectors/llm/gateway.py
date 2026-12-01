"""The one door to every LLM call.

A feature names a use case (see ``models.json``) and hands over a finished
prompt (``RenderedPrompt`` from ``control_plane.prompts``); a plain string
raises ``TypeError``. The gateway picks the model and params for the use case
(the client's own file first), the vendor plug (the client's, with today's
fallbacks when its keys are missing), retries once on the use case's fallback
model when the first is rejected, and tags Langfuse traces with the prompt's
``variant``.

    gateway = LlmGateway.for_client(client_config)
    response = gateway.parse("post_call_summary", prompt, SummaryModel)
    agent = gateway.agent_model("pre_call_agent", prompt, reasoning=..., ...)

Two kinds of call:

- One-shot calls (``create`` / ``parse`` and their async ``a*`` versions) send
  the request themselves: Chat Completions or Responses API, the shape each old
  call site used (the prompt as a single message or as the ``input``).
- ``chat_model`` and ``agent_model`` return a ready LangChain model for callers
  that stream, bind tools or use structured output through LangChain. They
  still take the prompt, and return the tracing metadata to attach.

Copied behaviour (from the old call sites, see the parity tests):

- Azure-configured use cases on a deployment without the Azure keys fall back
  to public OpenAI with a warning, per use case as in ``NO_AZURE_KEYS``.
- ``post_call_summary_unfiltered_retry`` always goes to public OpenAI.
- ``run_categorizer`` (the old ``openai.OpenAI`` client) always goes to public
  OpenAI, and its traces carry no ``prompt_variant`` (``NO_VARIANT_IN_TRACE``,
  as do the HCP / site match use cases).
- ``embed`` (text embeddings) picks its deployment from settings for the
  whole process (``embeddings.py``), as the old call site did.
- ``session_title_default`` (the chat title, which the old streaming path built
  with a plain ``ChatOpenAI``) always goes to public OpenAI.
- A client's ``connectors.llm_use_cases`` sends named use cases to another
  vendor than its default, as the old call sites chose per call (e.g. a
  client on public OpenAI whose chat agent used Azure). A
  use case whose vendor's keys are missing falls back exactly like the
  client-wide vendor does (``NO_AZURE_KEYS``).
- ``agent_model`` on Azure falls back to the deployment the endpoint URL names
  (no params), not to the use case's own fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from libs.logging.logging import get_logger

from control_plane.config import Settings, get_settings
from control_plane.connectors import registry
from control_plane.connectors.llm import embeddings, tracing
from control_plane.connectors.llm.base import LlmConnector, LlmNotConfigured
from control_plane.connectors.llm.capabilities import adapt_params
from control_plane.connectors.llm.models import (
    LlmConfig,
    acall_with_fallback,
    call_with_fallback,
    chat_model,
    get_llm_config,
    responses_kwargs,
)
from control_plane.connectors.llm.openai import OpenAiLlmConnector
from control_plane.prompts.base import RenderedPrompt

if TYPE_CHECKING:
    from control_plane.tenancy.domain.client_config import ClientConfig

try:  # patches the openai SDK process-wide so raw calls are traced
    import langfuse.openai  # noqa: F401

    _RAW_TRACED = True
except Exception:  # pragma: no cover - langfuse is a dependency
    _RAW_TRACED = False

logger = get_logger(__name__)

PROMPT_VARIANT = "prompt_variant"


@dataclass(frozen=True)
class UseModel:
    """Without the Azure keys: public OpenAI with this model, no params."""

    model: str


@dataclass(frozen=True)
class UseCase:
    """Without the Azure keys: route as this (public OpenAI) use case."""

    use_case: str


# What an Azure use case does on a deployment without the Azure keys, where
# the old call site did something other than keep the same model and params.
NO_AZURE_KEYS: Mapping[str, UseModel | UseCase] = {
    "post_call_summary": UseModel("gpt-4.1"),
    "python_executor_summary": UseModel("gpt-4.1"),
    "session_title": UseCase("session_title_default"),
}
# Use cases that call public OpenAI even when the client is on Azure.
PUBLIC_OPENAI_ONLY = frozenset(
    {"post_call_summary_unfiltered_retry", "run_categorizer", "session_title_default"}
)
# Use cases whose traces carry no ``prompt_variant``: the old call site was
# traced by the langfuse.openai wrapper without any metadata.
NO_VARIANT_IN_TRACE = frozenset(
    {
        "run_categorizer",
        # J&J's HCP / site match tools (client packs step 3c): their old
        # langfuse.openai calls sent no metadata either.
        "pre_call_hcp_match",
        "post_call_hcp_match",
        "post_call_site_match",
        # J&J's post-call summary (and its log rating), unfiltered retry,
        # feature extraction and compliance judge (client packs step 5a): their
        # old calls sent no prompt_variant metadata either.
        "post_call_summary",
        "post_call_summary_unfiltered_retry",
        "post_call_feature_extraction",
        "compliance_judge",
    }
)


@dataclass(frozen=True)
class Route:
    """Where one use case's requests go right now."""

    use_case: str
    connector: LlmConnector
    config: LlmConfig  # the config to call with (and fall back from)
    model: str  # the model sent first


@dataclass(frozen=True)
class PromptedModel:
    """A LangChain model for a prompt, and the tracing metadata to attach.

    Pass ``metadata`` as ``extra_metadata`` to ``apply_langfuse`` (or use
    ``LlmGateway.trace``) so the trace shows which prompt was used.
    """

    model: Any
    prompt: RenderedPrompt
    route: Route
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def vendor(self) -> str:
        return self.route.connector.name


def _require_prompt(prompt: object) -> RenderedPrompt:
    if not isinstance(prompt, RenderedPrompt):
        raise TypeError(
            "The LLM gateway takes a RenderedPrompt from control_plane.prompts, "
            f"not {type(prompt).__name__}"
        )
    return prompt


def _metadata(prompt: RenderedPrompt) -> dict[str, Any]:
    return {PROMPT_VARIANT: prompt.variant}


class LlmGateway:
    """Model calls for one client: its vendor plug and its model overrides."""

    def __init__(
        self,
        connector: LlmConnector | None,
        *,
        public: LlmConnector,
        overrides: Mapping[str, LlmConfig] | None = None,
        vendor: str | None = None,
        use_case_connectors: Mapping[str, LlmConnector | None] | None = None,
        settings: Settings | None = None,
    ) -> None:
        """``connector`` is the client's plug, or None when its keys are
        missing; ``public`` is public OpenAI, used for the fallbacks above.
        ``use_case_connectors`` are the plugs (or None) of use cases that go to
        another vendor than the client's default."""
        self.connector = connector
        self.public = public
        self.overrides = dict(overrides or {})
        self.vendor = vendor or (connector.name if connector else public.name)
        self.use_case_connectors = dict(use_case_connectors or {})
        # For the deployment-wide choices (embeddings); None = get_settings().
        self.settings = settings

    @classmethod
    def from_settings(
        cls,
        vendor: str,
        overrides: Mapping[str, LlmConfig] | None = None,
        settings: Settings | None = None,
        use_case_vendors: Mapping[str, str] | None = None,
    ) -> LlmGateway:
        settings = settings or get_settings()
        llm = settings.llm
        public = OpenAiLlmConnector.from_settings(llm)

        def plug(name: str) -> LlmConnector | None:
            try:
                return registry.llm(name).from_settings(llm)
            except LlmNotConfigured:
                return None

        plugs = {
            name: plug(name) for name in {vendor, *(use_case_vendors or {}).values()}
        }
        return cls(
            plugs[vendor],
            public=public,
            overrides=overrides,
            vendor=vendor,
            use_case_connectors={
                use_case: plugs[name]
                for use_case, name in (use_case_vendors or {}).items()
            },
            settings=settings,
        )

    @classmethod
    def for_client(
        cls, client: ClientConfig, settings: Settings | None = None
    ) -> LlmGateway:
        return cls.from_settings(
            client.connectors.llm,
            client.model_overrides(),
            settings,
            client.connectors.llm_use_cases,
        )

    # -- routing -----------------------------------------------------------

    def config(self, use_case: str) -> LlmConfig:
        """The model config for ``use_case`` (the client's own entry first)."""
        return get_llm_config(use_case, self.overrides)

    def connector_for(self, use_case: str) -> LlmConnector | None:
        """The plug ``use_case`` goes to (None when its keys are missing)."""
        if use_case in self.use_case_connectors:
            return self.use_case_connectors[use_case]
        return self.connector

    def route(self, use_case: str) -> Route:
        cfg = self.config(use_case)
        if use_case in PUBLIC_OPENAI_ONLY:
            return Route(use_case, self.public, cfg, cfg.model)
        connector = self.connector_for(use_case)
        if connector is not None:
            return Route(use_case, connector, cfg, cfg.model)
        rule = NO_AZURE_KEYS.get(use_case)
        if isinstance(rule, UseCase):
            logger.warning(
                "OPENAI_ENDPOINT_GPT_5_2 or OPENAI_KEY_GPT not set — "
                "falling back to standard OpenAI (%s) for %s",
                rule.use_case,
                use_case,
            )
            target = self.config(rule.use_case)
            return Route(rule.use_case, self.public, target, target.model)
        model = rule.model if isinstance(rule, UseModel) else cfg.model
        logger.warning(
            "OPENAI_ENDPOINT_GPT_5_2 or OPENAI_KEY_GPT not set — "
            "falling back to OPENAI_API_KEY with %s for %s",
            model,
            use_case,
        )
        return Route(use_case, self.public, cfg, model)

    # -- one-shot calls ----------------------------------------------------

    def create(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        *,
        api: str = "chat",
        role: str = "user",
        parts_before: Sequence[dict[str, Any]] = (),
        parts_after: Sequence[dict[str, Any]] = (),
        messages_before: Sequence[dict[str, Any]] = (),
        client_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> Any:
        """Send ``prompt`` and return the SDK response.

        ``api`` is ``"chat"`` (Chat Completions; the prompt is one ``role``
        message, as a list of content parts when ``parts_before`` /
        ``parts_after`` such as images are given, after any fixed
        ``messages_before`` such as a system message) or ``"responses"`` (the
        prompt is the ``input``). ``request`` is passed on
        (``timeout``, ``response_format``, ...).
        """
        route = self.route(use_case)
        client = route.connector.client(**(client_options or {}))
        return call_with_fallback(
            route.config,
            route.model,
            self._sender(
                use_case,
                client,
                "create",
                api,
                prompt,
                role,
                parts_before,
                parts_after,
                messages_before,
                request,
            ),
        )

    def parse(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        schema: type,
        *,
        api: str = "chat",
        role: str = "user",
        parts_before: Sequence[dict[str, Any]] = (),
        parts_after: Sequence[dict[str, Any]] = (),
        messages_before: Sequence[dict[str, Any]] = (),
        client_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> Any:
        """Like ``create``, parsed into ``schema`` (``.parsed`` /
        ``.output_parsed`` on the response, as the SDK returns it)."""
        route = self.route(use_case)
        client = route.connector.client(**(client_options or {}))
        return call_with_fallback(
            route.config,
            route.model,
            self._sender(
                use_case,
                client,
                "parse",
                api,
                prompt,
                role,
                parts_before,
                parts_after,
                messages_before,
                request,
                schema,
            ),
        )

    async def acreate(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        *,
        api: str = "chat",
        role: str = "user",
        parts_before: Sequence[dict[str, Any]] = (),
        parts_after: Sequence[dict[str, Any]] = (),
        messages_before: Sequence[dict[str, Any]] = (),
        client_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> Any:
        """Async ``create``."""
        route = self.route(use_case)
        client = route.connector.async_client(**(client_options or {}))
        return await acall_with_fallback(
            route.config,
            route.model,
            self._sender(
                use_case,
                client,
                "create",
                api,
                prompt,
                role,
                parts_before,
                parts_after,
                messages_before,
                request,
            ),
        )

    async def aparse(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        schema: type,
        *,
        api: str = "chat",
        role: str = "user",
        parts_before: Sequence[dict[str, Any]] = (),
        parts_after: Sequence[dict[str, Any]] = (),
        messages_before: Sequence[dict[str, Any]] = (),
        client_options: Mapping[str, Any] | None = None,
        **request: Any,
    ) -> Any:
        """Async ``parse``."""
        route = self.route(use_case)
        client = route.connector.async_client(**(client_options or {}))
        return await acall_with_fallback(
            route.config,
            route.model,
            self._sender(
                use_case,
                client,
                "parse",
                api,
                prompt,
                role,
                parts_before,
                parts_after,
                messages_before,
                request,
                schema,
            ),
        )

    @staticmethod
    def _sender(
        use_case: str,
        client: Any,
        method: str,
        api: str,
        prompt: RenderedPrompt,
        role: str,
        parts_before: Sequence[dict[str, Any]],
        parts_after: Sequence[dict[str, Any]],
        messages_before: Sequence[dict[str, Any]],
        request: Mapping[str, Any],
        schema: type | None = None,
    ):
        """The ``call(model, params)`` function the fallback runner calls."""
        text = _require_prompt(prompt).text
        extra = dict(request)
        if _RAW_TRACED and use_case not in NO_VARIANT_IN_TRACE:
            # Read and removed by the langfuse.openai wrapper; never sent.
            extra["metadata"] = {**extra.get("metadata", {}), **_metadata(prompt)}
        if api == "chat":
            content: Any = text
            if parts_before or parts_after:
                content = [*parts_before, {"type": "text", "text": text}, *parts_after]
            body = {"messages": [*messages_before, {"role": role, "content": content}]}
            if schema is not None:
                body["response_format"] = schema
            target = client.beta.chat.completions if schema else client.chat.completions
            translate = dict
        elif api == "responses":
            if parts_before or parts_after:
                raise ValueError("content parts are only supported with api='chat'")
            if messages_before:
                raise ValueError("earlier messages are only supported with api='chat'")
            body = {"input": text}
            if schema is not None:
                body["text_format"] = schema
            target = client.responses
            translate = responses_kwargs
        else:
            raise ValueError(f"api must be 'chat' or 'responses', not {api!r}")
        send = getattr(target, method)

        def call(model: str, params: dict[str, Any]) -> Any:
            # what this model accepts (effort levels, temperature): capabilities.py
            return send(
                model=model,
                **body,
                **adapt_params(model, {**translate(params), **extra}),
            )

        return call

    # -- embeddings ----------------------------------------------------------

    def embed(self, model: str, text: str) -> list[float]:
        """The embedding of ``text`` with ``model`` (see ``embeddings.py``: the
        deployment is chosen from settings, not by the client's vendor)."""
        return embeddings.embed(self.settings or get_settings(), model, text)

    # -- LangChain models ----------------------------------------------------

    def chat_model(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        *,
        responses_spelling: bool = False,
        **extra: Any,
    ) -> PromptedModel:
        """A LangChain chat model (Chat Completions) for ``prompt``, with the
        use case's fallback attached. ``responses_spelling`` translates the
        params with ``responses_kwargs``, as some old call sites did."""
        _require_prompt(prompt)
        route = self.route(use_case)
        # A credentials-missing substitute model gets no params and no fallback.
        cfg = (
            route.config
            if route.model == route.config.model
            else LlmConfig(route.model)
        )
        spell = responses_kwargs if responses_spelling else dict
        model = chat_model(
            cfg, lambda m, **p: route.connector.chat_model(m, **extra, **spell(p))
        )
        return PromptedModel(model, prompt, route, _metadata(prompt))

    def agent_model(
        self,
        use_case: str,
        prompt: RenderedPrompt,
        *,
        responses_spelling: bool = False,
        **extra: Any,
    ) -> PromptedModel:
        """A LangChain model that reaches the Responses API, for the streaming
        tool agents. ``extra`` (``reasoning``, ``output_version``,
        ``max_retries``, ...) is passed to every model built.

        On a vendor that pins a backup (Azure: the deployment the endpoint URL
        names) that backup replaces the use case's fallback, with no params;
        when the URL names none, the use case's fallback model is the backup.
        """
        _require_prompt(prompt)
        route = self.route(use_case)
        cfg = route.config
        if route.connector.pins_responses_backup:
            backup = route.connector.responses_backup_model() or (
                cfg.fallback.model if cfg.fallback else cfg.model
            )
            cfg = LlmConfig(
                cfg.model,
                cfg.params,
                None if backup == cfg.model else LlmConfig(backup),
            )
        spell = responses_kwargs if responses_spelling else dict
        model = chat_model(
            cfg,
            lambda m, **p: route.connector.responses_chat_model(m, **extra, **spell(p)),
        )
        return PromptedModel(model, prompt, route, _metadata(prompt))

    # -- tracing -------------------------------------------------------------

    def trace(
        self, prompt: RenderedPrompt, config: dict | None = None, **kwargs: Any
    ) -> dict:
        """``apply_langfuse`` with the prompt's variant in the trace metadata."""
        extra = {**(kwargs.pop("extra_metadata", None) or {}), **_metadata(prompt)}
        return tracing.apply_langfuse(config, extra_metadata=extra, **kwargs)
