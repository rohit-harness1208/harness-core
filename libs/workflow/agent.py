import asyncio
import copy
import importlib
import os
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from libs.acls.acl_constants import BASE_APPLICATION_ROLES
from libs.commons.utils.convert_floats_to_decimal import (
    convert_decimals_to_float,
)
from libs.data_models.workflow.workflow_models import DATA_SOURCE_MAPPING, AgentState
from libs.logging.logging import get_logger
from libs.tenant_contract.prompt_capabilities import (
    optional_kwargs,
    pre_selected_context_kwargs,
)
from libs.tenant_contract.registry import (
    get_prompt_provider,
    get_tenant_config_provider,
    get_workflow_tools_provider,
)
from libs.utils.s3_sync import (
    POLARIS_LOCAL_PATH,
    ensure_polaris_data_available,
)
from libs.workflow.langfuse_client import apply_langfuse
from libs.workflow.llm_models import LLMConfig, chat_model, get_llm_config
from libs.workflow.reasoning_config import reasoning_for_source
from libs.workflow.tools.get_document_data_refresh_log import (
    get_document_data_refresh_log,
)

logger = get_logger(__name__)
ENVIRONMENT = os.environ.get("ENVIRONMENT")

# One structured [turn_timing] line per turn with the "time to first X" latency
# milestones. Opt-in via env so it only emits where explicitly enabled (e.g. the
# ClientA latency-improvement deployment) and never floods other tenants' logs when
# this reaches shared branches. See HarnessAgent._mark_turn / _log_turn_timing.
TURN_TIMING_ENABLED = os.environ.get("HARNESS_TURN_TIMING_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
)
DOCUMENT_SOURCE_TOOLS = {"get_documents", "get_darwin_data", "get_ivis_data"}

# Smart Routing (Territory Map) tools. All take ``user_id`` (the rep email) as an
# InjectedToolArg; the territory/route tools additionally take the rep's origin
# (``latitude``/``longitude``) injected from chat session metadata.
_SMART_ROUTING_TOOLS = {
    "query_territory",
    "plan_my_day",
    # One tenant renamed summarize_hcp -> locate_hcp; another still binds the old
    # name, so BOTH must stay here or that tenant loses its injected user_id.
    # (This file ships in every tenant bundle, so it must not name tenants.)
    "locate_hcp",
    "summarize_hcp",
    "summarize_site",
}
_SMART_ROUTING_LOCATION_TOOLS = {"query_territory", "plan_my_day"}


def _coords_from_session_metadata(metadata):
    """Read the rep's origin from chat session metadata.

    The FE sends the device/map location in ``options.metadata`` (the same
    channel as ``tamUserId``); accept either ``latitude``/``longitude`` or the
    short ``lat``/``lng`` aliases. Returns ``(None, None)`` when absent so the
    tool falls back to its "share your location or name a place" text response.

    Uses the shared ``coerce_lat_lng`` validator (``libs.commons`` — not a tenant
    module, so ``agent.py`` stays tenant-agnostic) so chat/voice origins reject the
    same malformed inputs (NaN, ±inf, out-of-range) as the header-based REST path.

    Tolerates a non-dict ``metadata`` (returns ``(None, None)``) so a malformed
    session payload degrades gracefully instead of raising mid tool-injection.
    """
    from libs.commons.device_location import coerce_lat_lng

    md = metadata if isinstance(metadata, dict) else {}
    return coerce_lat_lng(
        md.get("latitude", md.get("lat")),
        md.get("longitude", md.get("lng")),
    )


def _pre_selected_context_from_session_metadata(metadata):
    """Read the rep's pre-call focus — the HCP/account whose directory flashcard
    they opened this session from — out of chat session metadata.

    Same ``options.metadata`` channel as the device coords above; the frontend
    attaches it to the OPENING message only, so a later turn legitimately has none
    and the rep is free to ask about someone else.

    Returns ``None`` for a missing key, a non-dict payload, or non-dict metadata, so
    a malformed request degrades to the pre-existing ask-who behaviour instead of
    raising during prompt assembly.
    """
    md = metadata if isinstance(metadata, dict) else {}
    payload = md.get("pre_selected_context")
    return payload if isinstance(payload, dict) and payload else None


def _map_card_events(new_messages_dict, session_id, run_id):
    """Build the ``map_card`` SSE event for this run's tool messages.

    One card per turn: if several tool messages in the run each carry an
    ``additional_kwargs.map_card`` (e.g. a territory lookup followed by a
    route), only the **last** one is emitted — the most recent / most specific
    card wins, so a single question never renders two map cards.
    ``new_messages_dict`` MUST be the this-run-only slice
    (``messages_dict[len(all_messages):]``); the caller is responsible for that
    scoping so prior-run cards are not re-emitted.
    """
    latest = None
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            card = msg.get("data", {}).get("additional_kwargs", {}).get("map_card")
            if card:
                latest = card
    if latest is None:
        return []
    return [
        {
            "event_type": "map_card",
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "session_id": session_id,
            "run_id": run_id,
            "map_card": latest,
        }
    ]


def _target_list_card_events(new_messages_dict, session_id, run_id):
    """Build the ``target_list`` SSE event for this run's tool messages.

    One card per turn: if several tool messages in the run each carry an
    ``additional_kwargs.target_list_card`` (e.g. build then save), only the
    **last** one is emitted — the most recent / most specific card wins, so a
    single question never renders two target-list cards. Mirrors
    ``_map_card_events``: ``new_messages_dict`` MUST be the this-run-only slice
    (``messages_dict[len(all_messages):]``); the caller is responsible for that
    scoping so prior-run cards are not re-emitted.
    """
    latest = None
    for msg in new_messages_dict:
        if msg.get("type") == "tool":
            card = (
                msg.get("data", {}).get("additional_kwargs", {}).get("target_list_card")
            )
            if card:
                latest = card
    if latest is None:
        return []
    return [
        {
            "event_type": "target_list",
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "session_id": session_id,
            "run_id": run_id,
            "target_list": latest,
        }
    ]


# Tools whose output cannot reach the screen when the agent is answering for a
# voice call. ``get_analysis`` re-enters this agent with session_type="voice" and
# returns a plain string, so the table card (an SSE event on the session bus, not a
# LiveKit ui_action publish) would be drawn nowhere while the spoken answer shrank
# to a lead sentence. Voice calls the real render_table through its own tool path.
_VOICE_SESSION_EXCLUDED_TOOLS = frozenset({"render_table"})


def _tools_for_session(tools, session_type):
    """Drop the tools that cannot work for this session type (new list)."""
    if (session_type or "").lower() != "voice":
        return list(tools)
    return [t for t in tools if t.name not in _VOICE_SESSION_EXCLUDED_TOOLS]


def _table_card_events(new_messages_dict, session_id, run_id):
    """Build the ``table_data`` SSE events for this run's tool messages.

    ``render_table`` returns its grid in ``additional_kwargs.table_data``. The
    voice path forwards it to LiveKit; chat has to emit it as a dedicated event
    or the frontend never draws the card.

    Unlike ``_map_card_events`` this emits EVERY distinct table, in order: one
    question can legitimately ask for two lists, and the card is cheap. An
    identical payload (the model re-calling the tool with the same rows) is
    emitted once. ``new_messages_dict`` MUST be the this-run-only slice
    (``messages_dict[len(all_messages):]``), as for the other card helpers.
    """
    events = []
    seen = []
    for msg in new_messages_dict:
        if msg.get("type") != "tool":
            continue
        table = msg.get("data", {}).get("additional_kwargs", {}).get("table_data")
        if not isinstance(table, dict) or not table or table in seen:
            continue
        seen.append(table)
        events.append(
            {
                "event_type": "table_data",
                "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                "session_id": session_id,
                "run_id": run_id,
                # Copied: the event goes to the bus while the original is persisted
                # in the tool message, and neither may be able to rewrite the other.
                "table_data": copy.deepcopy(table),
            }
        )
    return events


def reasoning_summary_text(event: dict) -> str:
    """Return the reasoning-summary text a ``reasoning_delta`` event will render.

    Reads the same place the frontend does — ``message.data.content[0].summary``,
    joining the ``text`` of each summary part — so anything measuring reasoning
    output cannot drift from what actually reaches the UI.

    Returns ``""`` for the block-open delta, which carries a summary part with
    empty text before any token has arrived.
    """
    content = (event.get("message") or {}).get("data", {}).get("content")
    if not isinstance(content, list) or not content:
        return ""
    first = content[0]
    if not isinstance(first, dict):
        return ""
    summary = first.get("summary")
    if not isinstance(summary, list):
        return ""
    return "".join(part.get("text", "") for part in summary if isinstance(part, dict))


# The Azure gateway serves the Responses API only on its ``v1`` surface, and only
# with this api-version. See ``_build_chat_model``.
AZURE_V1_API_VERSION = "preview"


def _azure_configured() -> bool:
    """True when the Azure gateway credentials are both present.

    Used instead of ``isinstance(model, AzureChatOpenAI)`` because the Azure path
    now builds a ``ChatOpenAI`` (see ``_build_chat_model``), so the type no longer
    identifies the provider.
    """
    return bool(os.getenv("OPENAI_ENDPOINT_GPT_5_2")) and bool(
        os.getenv("OPENAI_KEY_GPT")
    )


def _azure_base_and_deployment(endpoint: str) -> tuple[str, Optional[str]]:
    """Split the configured endpoint into a base URL and a deployment name
    (``None`` when the URL names none).

    The endpoint is a full operation URL behind an API Management gateway, e.g.
    ``https://<gw>/openai-gpt-5/openai/deployments/gpt-5.2/chat/completions?api-version=...``
    The base must retain the gateway's product prefix (``/openai-gpt-5``), so the
    split is on ``/openai/deployments/`` — taking scheme+host alone drops the
    prefix and every request 404s.
    """
    if "/openai/deployments/" in endpoint:
        base, tail = endpoint.split("/openai/deployments/", 1)
        deployment = tail.split("/", 1)[0].split("?", 1)[0]
        return base, deployment or None
    return endpoint, None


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
    becomes ``{"type": "message", ..., "id": msg_id}``. ClientA's endpoint is an API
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
    path** (``HarnessAgent._strip_reasoning_history``): direct OpenAI has a single
    logical resource, so ids always resolve and the continuity is worth keeping.
    This function stays environment-free so it can be tested directly.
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


def _build_chat_model(source, reasoning, tenant_id=None) -> ChatOpenAI:
    """
    Build LangChain chat model.
    Prefers Azure (OPENAI_ENDPOINT_GPT_5_2 + OPENAI_KEY_GPT).
    Falls back to standard OpenAI (OPENAI_API_KEY).

    Model + params: ``pre_call_agent`` in ``libs/workflow/llm_models.json``
    (a tenant's own llm_models.json can pin a different one).
    ``reasoning`` (effort + summary) stays owned by ``reasoning_config``.
    """
    cfg = get_llm_config("pre_call_agent", tenant_id)
    endpoint = os.getenv("OPENAI_ENDPOINT_GPT_5_2", "")
    azure_key = os.getenv("OPENAI_KEY_GPT", "")

    if endpoint and azure_key:
        base_url, url_deployment = _azure_base_and_deployment(endpoint)
        # No deployment in the URL: fall back to the configured fallback model.
        url_deployment = url_deployment or (
            cfg.fallback.model if cfg.fallback else cfg.model
        )
        # Reasoning summaries exist only on the Responses API, so this branch has
        # to reach it — previously it passed neither ``reasoning`` nor
        # ``output_version``, answered over Chat Completions, and produced no
        # reasoning at all while reporting success.
        #
        # On this gateway the Responses route is served ONLY by the ``v1`` surface
        # with ``api-version=preview``. Measured in-pod against ClientA dev
        # (2026-08-12), deployment gpt-5.2, 12 combinations:
        #   * classic ``/openai/responses`` -> 404 on every api_version, including
        #     "preview"
        #   * v1 ``/openai/v1/responses`` + "preview" -> 200, 90 summary deltas
        #   * v1 + any dated api_version -> 400 "API version not supported"
        #
        # ``AzureChatOpenAI`` cannot reach it: the SDK builds
        # ``<endpoint>/openai[/deployments/<dep>]`` and has no v1 mode, so it can
        # only ever hit the 404 path. Hence a ``ChatOpenAI`` pointed at the v1
        # base, carrying the gateway's ``api-key`` header alongside the SDK's
        # bearer auth.
        #
        # The configured deployment's fallback is the one the endpoint URL names
        # — exactly the pre-config behaviour — so a gateway without the
        # configured deployment keeps serving chat as before.
        azure_cfg = LLMConfig(
            cfg.model,
            cfg.params,
            None if url_deployment == cfg.model else LLMConfig(url_deployment),
        )
        return chat_model(
            azure_cfg,
            lambda model, **params: ChatOpenAI(
                api_key=azure_key,
                base_url=f"{base_url.rstrip('/')}/openai/v1/",
                default_query={"api-version": AZURE_V1_API_VERSION},
                default_headers={"api-key": azure_key},
                model=model,
                reasoning=reasoning,
                output_version="responses/v1",
                max_retries=3,
                **params,
            ),
        )

    logger.warning(
        "OPENAI_ENDPOINT_GPT_5_2 or OPENAI_KEY_GPT not set — "
        "falling back to OPENAI_API_KEY"
    )
    return chat_model(
        cfg,
        lambda model, **params: ChatOpenAI(
            model=model,
            reasoning=reasoning,
            output_version="responses/v1",
            max_retries=3,
            **params,
        ),
    )


class HarnessAgent:
    def __init__(
        self,
        session_id: Optional[str] = None,
        session_type: Optional[str] = None,
        user_id: Optional[str] = None,
        provider_user_id: Optional[str] = None,
        user_role: Optional[str] = None,
        thread_id: Optional[str] = None,
        existing_messages: Optional[list] = None,
        run_id: Optional[str] = None,
        user_email: Optional[str] = None,
        user_persona: Optional[str] = None,
        tenant_id: Optional[str] = None,
        source: Optional[str] = None,
        client_system_prompt: Optional[str] = None,
        session_metadata: Optional[dict] = None,
    ):
        self.client_system_prompt = client_system_prompt
        # Chat session metadata (FE ``options.metadata``); carries the rep's
        # device/map location for the Smart Routing tools. Coerced to a dict so
        # the no-location / malformed-payload path stays graceful (lat/lng → None).
        self.session_metadata = (
            session_metadata if isinstance(session_metadata, dict) else {}
        )
        self.reasoning = reasoning_for_source(source)
        self.model = _build_chat_model(
            source, self.reasoning, tenant_id or os.getenv("TENANT_NAME")
        )
        # ``prompt_cache_key`` is an OpenAI Responses-API field; the Azure gateway
        # rejects it ("Unrecognized request argument"). Only forward it on the
        # OpenAI path.
        #
        # Must key off the *configuration*, not the model class: the Azure branch
        # now returns a ``ChatOpenAI`` pointed at the gateway's v1 surface, so an
        # ``isinstance(..., AzureChatOpenAI)`` test would report False and start
        # sending the field straight to Azure.
        self._supports_prompt_cache_key = not _azure_configured()
        # Reasoning/function_call items carry an id bound to the Azure resource
        # that created them, and ClientA's gateway fronts several. Only strip them
        # there: on direct OpenAI there is one logical resource, the id always
        # resolves, and stripping would give up cross-round-trip reasoning
        # continuity for nothing. See strip_resource_bound_ids.
        self._strip_reasoning_history = _azure_configured()
        self.session_id = session_id or str(uuid.uuid4())
        self.session_type = (session_type or "text").lower()
        self.user_id = user_id
        self.provider_user_id = provider_user_id
        self.user_role = user_role
        self.thread_id = thread_id or str(uuid.uuid4())
        self.existing_messages = existing_messages or []
        self.run_id = run_id
        self.source = source
        self.tenant_id = tenant_id or os.getenv(
            "TENANT_NAME"
        )  # no default; required for prompt/workflow providers
        self.config = {
            "configurable": {
                "thread_id": self.thread_id,
            }
        }
        self.user_email = user_email
        self.user_persona = self._resolve_selected_user_persona(user_persona)
        self.tools = get_workflow_tools_provider(
            self.tenant_id
        ).get_workflow_tools_for_persona(
            self.tenant_id,
            persona=self.user_persona,
            # clienta's pre-call tier needs the persona AND the rep's sleeve, which
            # only a persona_mapping lookup gives — and ``user_persona`` is None
            # for clienta (no tenant get_selected_user_context). Hand the provider
            # the rep id so it can resolve what it needs itself.
            provider_user_id=self.provider_user_id,
        )
        # these tools are polaris_hq-only; strip them from all other sessions
        _POLARIS_ONLY_TOOLS = {"get_chart_schema", "plot_chart"}
        # these tools are NOT available in polaris_hq (field-rep tools)
        _EXCLUDE_FROM_POLARIS = {
            "get_hcp_info",
            "get_site_info",
            "get_documents",
            "get_darwin_data",
        }
        if source == "polaris_hq":
            self.tools = [t for t in self.tools if t.name not in _EXCLUDE_FROM_POLARIS]
        else:
            self.tools = [t for t in self.tools if t.name not in _POLARIS_ONLY_TOOLS]
        self.tools = _tools_for_session(self.tools, self.session_type)
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.model = self.model.bind_tools(self.tools)
        # System prompt is invariant across the round-trips of a single run
        # (rep_context, today_date, tools don't change mid-turn), but the agent
        # loops agent->tools->agent, calling _call_model N+1 times. Rebuilding the
        # prompt each round-trip re-runs get_rep_context (a ~7s HCP-card query in
        # QA) and the full config/tool assembly every time. A HarnessAgent instance
        # is created once per run (see streaming_execution._create_agent), so an
        # instance-level cache makes the prompt build once per turn, not per
        # round-trip. Set by _call_model on first use.
        self._system_prompt_cache: Optional[str] = None
        self._build_graph()

    def _resolve_selected_user_persona(
        self, fallback_persona: Optional[str]
    ) -> Optional[str]:
        if self.provider_user_id and self.source != "polaris_hq":
            try:
                mod = __import__(
                    f"libs.tenant_configs.{self.tenant_id}.user_seeder",
                    fromlist=["get_selected_user_context"],
                )
                get_ctx = getattr(mod, "get_selected_user_context", None)
                if get_ctx is not None:
                    return get_ctx(
                        self.tenant_id,
                        self.provider_user_id,
                        default_persona=fallback_persona or "tam",
                    ).persona
            except (ImportError, AttributeError):
                pass
        return fallback_persona

    def _mark_turn(self, name: str) -> None:
        """Record a per-turn latency milestone (first-write-wins), relative to the
        turn start stamped at the top of ``run_with_streaming``.

        Used to answer four "time to first X" questions that the per-step
        ``[timing]`` logs alone cannot, because they are cross-node (the OpenAI
        call lives in ``_call_model`` but the reasoning/content chunks surface in
        the ``run_with_streaming`` astream loop):
          1. server receive -> first OpenAI call (``first_openai_call``)
          2. -> first reasoning token          (``first_reasoning``)
          3. -> first non-reasoning token      (``first_content``)
          (4. -> first visible token in the FE is client-side; measure it from
           the SSE stream with a local latency harness that reads the stream.)

        First-write-wins so tool round-trips (``_call_model`` runs T+1 times per
        turn) don't overwrite the first mark. Gated by ``TURN_TIMING_ENABLED`` so
        it is a true no-op (not even a ``perf_counter`` read) where disabled. Also
        a no-op if the turn was not started via ``run_with_streaming`` (e.g. a
        direct node call in a test).
        """
        if not TURN_TIMING_ENABLED:
            return
        marks = getattr(self, "_turn_marks", None)
        if marks is None or name in marks:
            return
        marks[name] = time.perf_counter() - self._turn_t0

    def _log_turn_timing(self) -> None:
        """Emit a single greppable ``[turn_timing]`` summary line for the turn.

        One line per turn (negligible cost), so latency milestones are visible in
        plain logs without Langfuse (disabled in dev/qa). Absent marks render as
        ``na`` — e.g. ``first_reasoning`` never fires on the Azure path, which
        streams content as a plain string with no reasoning summary chunks.
        """
        if not TURN_TIMING_ENABLED:
            return
        marks = getattr(self, "_turn_marks", None)
        if not marks:
            return
        marks.setdefault("total", time.perf_counter() - self._turn_t0)

        def fmt(key: str) -> str:
            value = marks.get(key)
            return f"{value:.3f}s" if value is not None else "na"

        logger.info(
            "[turn_timing] component=workflow_agent tenant_id=%s source=%s "
            "session_type=%s run_id=%s first_openai_call=%s first_token=%s "
            "first_reasoning=%s first_content=%s first_tool_call=%s total=%s",
            self.tenant_id,
            self.source,
            self.session_type,
            self.run_id,
            fmt("first_openai_call"),
            fmt("first_token"),
            fmt("first_reasoning"),
            fmt("first_content"),
            fmt("first_tool_call"),
            fmt("total"),
        )

    def _log_timing(
        self,
        step: str,
        start: float,
        *,
        tool_name: Optional[str] = None,
        size: Optional[int] = None,
    ) -> None:
        tool_text = f" tool={tool_name}" if tool_name else ""
        size_text = f" size={size}" if size is not None else ""
        logger.info(
            "[timing] component=workflow_agent step=%s tenant_id=%s "
            "session_type=%s source=%s user_id=%s provider_user_id=%s persona=%s "
            "elapsed=%.3fs%s%s",
            step,
            self.tenant_id,
            self.session_type,
            self.source,
            self.user_id,
            self.provider_user_id,
            self.user_persona,
            time.perf_counter() - start,
            tool_text,
            size_text,
        )

    def _get_structured_data_refresh_log(self, tam_user_id: str):
        """Get structured data refresh log for a TAM user"""
        list_of_files = [
            "dim_hcp",
            "dim_site",
            "fact_hcp_interactions",
            "fact_nba",
            "fact_sales",
        ]
        doc_ids = []
        for file in list_of_files:
            doc_ids.append(
                f"data/structured/processed/filtered/{tam_user_id}/data/{file}.csv"
            )

        if not doc_ids or len(doc_ids) == 0:
            return {}
        refresh_logs = get_document_data_refresh_log(doc_ids)
        return refresh_logs

    def _get_file_display_name(self, filename: str) -> str:
        """Get display name for a data file based on its name"""
        try:
            filename_lower = filename.lower()

            # Direct lookup in the mapping dictionary
            if filename_lower in DATA_SOURCE_MAPPING:
                return DATA_SOURCE_MAPPING[filename_lower]

            return filename
        except Exception as e:
            logger.error(f"Error getting file display name for '{filename}': {e}")
            return filename

    def _get_tenant_structured_data_builder(self):
        """Return tenant-specific structured data metadata builder if available."""
        if not self.tenant_id:
            return None

        module_name = (
            f"libs.tenant_configs.{self.tenant_id}.structured_data_refresh_metadata"
        )
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:
                return None
            logger.warning(
                "Failed importing tenant structured data builder %s: %s",
                module_name,
                exc,
            )
            return None
        except Exception as exc:
            logger.warning(
                "Failed importing tenant structured data builder %s: %s",
                module_name,
                exc,
            )
            return None

        builder = getattr(module, "build_structured_data_metadata", None)
        return builder if callable(builder) else None

    def _get_tenant_config_safe(self) -> dict:
        """Fetch this tenant's config, returning ``{}`` when unavailable."""
        if not self.tenant_id:
            return {}
        try:
            return (
                get_tenant_config_provider(self.tenant_id).get_tenant_config(
                    self.tenant_id
                )
                or {}
            )
        except (LookupError, ValueError, TypeError) as e:
            logger.debug("No tenant config provider or structured_data_display: %s", e)
            return {}

    def _build_structured_data(self, provider_user_id: str) -> list:
        """Build structured data from refresh logs"""
        if not provider_user_id:
            return []

        try:
            tenant_builder = self._get_tenant_structured_data_builder()
            if tenant_builder is not None:
                # session_id goes ONLY to builders that declare it, so a tenant that
                # has not opted in keeps a byte-identical call. A builder may use it
                # to scope caching to one chat: the UI dedupes these entries by
                # doc_id and keeps the FIRST, so a value recomputed mid-session is
                # discarded anyway — the meaningful refresh boundary is a new chat.
                extra = optional_kwargs(tenant_builder, session_id=self.session_id)
                return tenant_builder(
                    provider_user_id=provider_user_id,
                    tenant_id=self.tenant_id,
                    persona=self.user_persona,
                    include_tenant_config=True,
                    **extra,
                )

            tenant_config = self._get_tenant_config_safe()

            # Legacy CSV-era filtered refresh logs. DB-backed tenants (e.g.
            # ClientA) have no such CSVs, so this lookup only emits "No refresh log"
            # warnings and adds post-run latency. Gate it behind an opt-out flag
            # (default on to preserve behavior for any tenant that relies on it).
            refresh_logs = {}
            if tenant_config.get("structured_data_csv_refresh_enabled", True):
                fetched = self._get_structured_data_refresh_log(provider_user_id)
                if isinstance(fetched, dict):
                    refresh_logs = fetched

            # Transform refresh_logs from object to array of objects
            structured_data = []
            for doc_id, log_data in refresh_logs.items():
                # Skip if log_data is None to avoid AttributeError
                if log_data is None:
                    continue

                # Extract display_name from either a legacy CSV doc_id or a DB dataset id.
                filename = (
                    doc_id.split(":", 1)[1]
                    if doc_id.startswith("structured_db:")
                    else Path(doc_id).name
                )
                if filename.endswith(".csv"):
                    filename = filename[:-4]  # Remove .csv extension

                display_name = self._get_file_display_name(filename)
                structured_data.append(
                    {
                        "doc_id": doc_id,
                        "display_name": display_name,
                        "refresh_log": {
                            "lastCheckTimestamp": log_data.get("lastCheckTimestamp"),
                            "refreshTimestamp": log_data.get("refreshTimestamp"),
                        },
                    }
                )

            # Append config-based display entries from tenant config provider
            for entry in tenant_config.get("structured_data_display", []):
                display_name = entry.get("display_name")
                if not display_name:
                    continue
                structured_data.append(
                    {
                        "doc_id": f"config:{display_name.lower().replace(' ', '_')}",
                        "display_name": display_name,
                        "refresh_log": {
                            "lastCheckTimestamp": entry.get("lastCheckTimestamp"),
                            "refreshTimestamp": entry.get("refreshTimestamp"),
                        },
                    }
                )

            return structured_data
        except Exception as e:
            logger.warning(f"Failed to build structured data: {e}")
            return []

    def _build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", self._tool_node)

        # Set entry point
        workflow.set_entry_point("agent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )

        # Add normal edge
        workflow.add_edge("tools", "agent")
        checkpointer = InMemorySaver()

        self.graph = workflow.compile(checkpointer=checkpointer)

    async def _should_continue(self, state: AgentState):
        messages = state["messages"]
        last_message = messages[-1]
        # If there is no function call, then we finish
        if not last_message.tool_calls:
            return "end"
        # Otherwise if there is, we continue
        else:
            return "continue"

    def _pre_selected_context(self) -> Optional[dict]:
        """The HCP/account this session was opened from, if any. See
        ``_pre_selected_context_from_session_metadata``."""
        return _pre_selected_context_from_session_metadata(self.session_metadata)

    def _prompt_cache_key(self) -> str:
        """Stable per-rep key so OpenAI routes a rep's turns to the same prompt-cache
        machine.

        The chat prompt's system + tool-schema prefix (~25k tokens, ~40% tools) is
        identical across a rep's turns, so it should be served from cache after the
        first call. But OpenAI prompt caching is per-machine, and without a cache key
        low-traffic requests scatter across machines — so the identical prefix is
        recomputed every turn (observed cache_read=0 even on same-session turns
        inside the cache window). Keying by rep pins routing (fixes same-session and
        same-day hits) while spreading load and staying well under OpenAI's
        ~15 req/min-per-key guidance. See ticket-llm-response-latency.md item 3.
        """
        # A focused turn carries an extra tail block, so it must not claim the
        # unfocused prefix's cache slot. Keyed on PRESENCE, not on which HCP — one
        # bucket per rep per shape, rather than scattering routing across every card
        # the rep opens (which would defeat the caching this key exists to enable).
        return ":".join(
            [
                self.tenant_id or "clienta",
                self.source or "chat",
                self.provider_user_id or "anon",
                (
                    "focus"
                    if _pre_selected_context_from_session_metadata(
                        self.session_metadata
                    )
                    else "nofocus"
                ),
            ]
        )

    async def _call_model(self, state: AgentState, config: RunnableConfig):
        """Call the model"""
        prompt_start = time.perf_counter()
        if self.client_system_prompt:
            system_prompt = SystemMessage(self.client_system_prompt)
        else:
            # Build once per run and reuse across round-trips. The prompt is
            # turn-invariant, so this removes the per-round-trip rebuild — most
            # importantly the ~7s rep_context HCP-card query on QA, which
            # otherwise runs once per (T+1) round-trips.
            if self._system_prompt_cache is None:
                provider = get_prompt_provider(self.tenant_id)
                # The focus is offered, not imposed: only a provider that declares
                # ``pre_selected_context`` is handed one (clienta today). Keeps this
                # tenant-agnostic call site out of every other tenant's business —
                # see libs/tenant_contract/prompt_capabilities.py.
                self._system_prompt_cache = provider.get_system_prompt(
                    self.provider_user_id,
                    self.tenant_id,
                    source=self.source,
                    **pre_selected_context_kwargs(
                        provider.get_system_prompt, self._pre_selected_context()
                    ),
                )
            system_prompt = SystemMessage(self._system_prompt_cache)
        self._log_timing(
            "build_system_prompt",
            prompt_start,
            size=len(system_prompt.content or ""),
        )
        model_start = time.perf_counter()
        # Mark 1: server receive -> first OpenAI call. First-write-wins, so on a
        # multi-round-trip turn only the first (pre-tool) model call is captured —
        # exactly the "how long before we reach OpenAI" number we want.
        self._mark_turn("first_openai_call")
        cache_kwargs = (
            {"prompt_cache_key": self._prompt_cache_key()}
            if self._supports_prompt_cache_key
            else {}
        )
        history = (
            strip_resource_bound_ids(state["messages"])
            if self._strip_reasoning_history
            else state["messages"]
        )
        response = await self.model.ainvoke(
            [system_prompt] + history,
            config,
            **cache_kwargs,
        )
        self._log_timing("model_ainvoke", model_start)

        # AzureChatOpenAI may not populate response_metadata["id"] like ChatOpenAI does.
        # Backfill it so the frontend sees a consistent structure regardless of provider.
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict) and "id" not in meta:
            raw = response.id or ""
            meta["id"] = raw if not raw.startswith("lc_run-") else str(uuid.uuid4())

        # Check if response already has run_id in additional_kwargs
        existing_run_id = response.additional_kwargs.get(
            "runId"
        ) or response.additional_kwargs.get("run_id")
        if not existing_run_id and self.run_id:
            response.additional_kwargs["run_id"] = self.run_id
        if "message_id" not in response.additional_kwargs:
            # Prefer the actual API response ID from metadata (resp_xxx / chatcmpl-xxx).
            # AzureChatOpenAI returns a LangChain-internal lc_run- ID — fall back to UUID.
            api_id = meta.get("id") if isinstance(meta, dict) else None
            raw_id = api_id or response.id or ""
            msg_id = raw_id if not raw_id.startswith("lc_run-") else str(uuid.uuid4())
            response.additional_kwargs["message_id"] = msg_id
        response.additional_kwargs.setdefault(
            "timestamp", int(datetime.now(timezone.utc).timestamp() * 1000)
        )

        return {"messages": [response]}

    @staticmethod
    def _count_document_tool_details(messages: list) -> int:
        """Count prior document-style tool results for source_id numbering."""
        document_count = 0

        for message in messages:
            try:
                message_type = getattr(message, "type", None) or (
                    message.get("type") if isinstance(message, dict) else None
                )
                message_name = getattr(message, "name", None) or (
                    message.get("name") if isinstance(message, dict) else None
                )
                if message_type != "tool" or message_name not in DOCUMENT_SOURCE_TOOLS:
                    continue

                additional_kwargs = getattr(message, "additional_kwargs", None) or (
                    message.get("additional_kwargs")
                    if isinstance(message, dict)
                    else None
                )
                tool_details = (
                    additional_kwargs.get("tool_details")
                    if isinstance(additional_kwargs, dict)
                    else None
                )
                if isinstance(tool_details, list):
                    document_count += len(tool_details)
            except Exception as e:
                logger.warning(f"Error counting document tool details: {e}")
                continue

        return document_count

    async def _tool_node(self, state: AgentState):
        """Call the tools"""
        total_start = time.perf_counter()
        outputs = []
        next_document_source_id = self._count_document_tool_details(state["messages"])
        for tool_call in state["messages"][-1].tool_calls:
            tool_start = time.perf_counter()
            # Add tool-specific arguments
            tool_args = tool_call["args"].copy()
            tool_name = tool_call["name"]

            if tool_name == "python_executor":
                _polaris_admin_roles = {
                    BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
                    BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
                    BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
                }
                logger.info(
                    f"[polaris] user_id={self.user_id} user_role={self.user_role!r} source={self.source!r}"
                )
                if (
                    self.source == "polaris_hq"
                    and self.user_role not in _polaris_admin_roles
                ):
                    logger.warning(
                        f"Blocked polaris_hq DB execution for non-admin user {self.user_id} (role={self.user_role})"
                    )
                    outputs.append(
                        ToolMessage(
                            content="Access denied: You do not have permission to run analytics queries.",
                            name=tool_name,
                            tool_call_id=tool_call["id"],
                            additional_kwargs={"run_id": self.run_id},
                        )
                    )
                    continue
                else:
                    tool_args["source"] = self.source
                if self.source == "polaris_hq":
                    # Sync combined S3 data (all TAMs) to local polaris cache
                    try:
                        ensure_polaris_data_available()
                        tool_args["workdir"] = str(POLARIS_LOCAL_PATH.resolve())
                    except Exception as e:
                        logger.warning(f"[polaris] Failed to sync S3 data: {e}")
                    tool_args["user_email"] = self.user_email
                else:
                    if not self.provider_user_id:
                        logger.warning(
                            f"Blocked python_executor for user {self.user_id}: no provider_user_id"
                        )
                        outputs.append(
                            ToolMessage(
                                content="Data access is unavailable for this session.",
                                name=tool_name,
                                tool_call_id=tool_call["id"],
                                additional_kwargs={"run_id": self.run_id},
                            )
                        )
                        continue
                    else:
                        # Structured-data executor path: the tool loads scoped
                        # Postgres DataFrames using this identity/persona.
                        tool_args["provider_user_id"] = self.provider_user_id
                        tool_args["tenant_name"] = self.tenant_id
                        tool_args["persona"] = self.user_persona
                        tool_args["user_email"] = self.user_email

            elif tool_name == "get_documents":
                # Pass conversation state for document counter
                tool_args["conversation_state"] = {"messages": state["messages"]}
                tool_args["persona"] = self.user_persona

            elif tool_name == "get_hcp_info":
                tool_args["user_id"] = self.provider_user_id
                tool_args["persona"] = self.user_persona
                tool_args["tenant_id"] = self.tenant_id

            elif tool_name == "get_site_info":
                tool_args["user_id"] = self.provider_user_id
                tool_args["persona"] = self.user_persona

            elif tool_name == "search_publications":
                tool_args["tenant_id"] = self.tenant_id

            elif tool_name == "build_target_list":
                tool_args["user_id"] = self.provider_user_id
                tool_args["persona"] = self.user_persona
                tool_args["tenant_id"] = self.tenant_id
                # Acting-account dimension of the composite owner key (#1416):
                # self.user_id is the Cognito sub (user.sub or user.id). The tool
                # composes {account_sub}::{provider_user_id} for the save so an
                # admin viewing a rep writes to their own sandbox, never the rep's.
                tool_args["account_sub"] = self.user_id

            elif tool_name == "get_saved_target_lists":
                tool_args["user_id"] = self.provider_user_id
                tool_args["tenant_id"] = self.tenant_id
                # Same composite read scope as the save path (#1416).
                tool_args["account_sub"] = self.user_id

            elif tool_name == "get_darwin_data":
                tool_args["tam_user_id"] = self.provider_user_id
                tool_args["persona"] = self.user_persona
                # Pass conversation state for document counter
                tool_args["conversation_state"] = {"messages": state["messages"]}
                # site_name and user_query should be provided by the LLM in tool_call["args"]
                # They are automatically included in tool_args from tool_call["args"].copy()

            elif tool_name == "get_ivis_data":
                tool_args["conversation_state"] = {"messages": state["messages"]}
                # IVIS is TA-specific: the tool scopes the search to this rep's TA.
                tool_args["user_id"] = self.provider_user_id

            elif tool_name.startswith("wizard_"):
                tool_args["user_id"] = self.provider_user_id

            elif tool_name == "get_super_summaries":
                # Chat-path counterpart of the voice build_tool_args wiring. The
                # rep is resolved by email, matching the tool's
                # LOWER(u.provider_user_id) join.
                tool_args["user_id"] = self.provider_user_id

            elif tool_name in _SMART_ROUTING_TOOLS:
                # Chat-path equivalent of the voice build_tool_args wiring: the
                # rep is resolved by email (provider_user_id); the territory/route
                # tools also need the rep origin (lat/lng) from session metadata.
                tool_args["user_id"] = self.provider_user_id
                if tool_name in _SMART_ROUTING_LOCATION_TOOLS:
                    latitude, longitude = _coords_from_session_metadata(
                        self.session_metadata
                    )
                    tool_args["latitude"] = latitude
                    tool_args["longitude"] = longitude

            elif tool_name == "get_rx_trend":
                # Rx trend chart tool: inject the rep + persona (persona scopes
                # the sales and gates MSL), mirroring the voice build_tool_args.
                tool_args["user_id"] = self.provider_user_id
                tool_args["persona"] = self.user_persona

            if tool_name in DOCUMENT_SOURCE_TOOLS:
                tool_args["start_source_id"] = next_document_source_id

            tool_result = await self.tools_by_name[tool_name].ainvoke(tool_args)
            self._log_timing(
                "tool_ainvoke",
                tool_start,
                tool_name=tool_name,
                size=(
                    len(str(tool_result.get("context", "")))
                    if isinstance(tool_result, dict)
                    else None
                ),
            )
            logger.debug(f"--------- Invoked tool {tool_name}")

            additional_kwargs = tool_result["extra_kwargs"].copy()
            existing_run_id = additional_kwargs.get("runId") or additional_kwargs.get(
                "run_id"
            )
            if not existing_run_id and self.run_id:
                additional_kwargs["run_id"] = self.run_id
            if "message_id" not in additional_kwargs:
                msg_id = str(uuid.uuid4())
                additional_kwargs["message_id"] = msg_id
            additional_kwargs.setdefault(
                "timestamp", int(datetime.now(timezone.utc).timestamp() * 1000)
            )

            tool_details = additional_kwargs.get("tool_details")
            if tool_name in DOCUMENT_SOURCE_TOOLS and isinstance(tool_details, list):
                next_document_source_id += len(tool_details)

            outputs.append(
                ToolMessage(
                    content=tool_result["context"],
                    name=tool_name,
                    tool_call_id=tool_call["id"],
                    additional_kwargs=additional_kwargs,
                )
            )
        self._log_timing("tool_node_total", total_start, size=len(outputs))
        return {"messages": outputs}

    def _classify_chunk(self, message_chunk):
        """Determine event type and accumulation strategy"""
        message_type = type(message_chunk).__name__

        # Handle ToolMessage
        if message_type == "ToolMessage":
            return "tool_result", None, True

        # Handle HumanMessage
        if message_type == "HumanMessage":
            return "human_message", None, True

        # Handle AI messages
        if "AIMessage" in message_type:
            content = message_chunk.content

            # Check for complete tool calls (not streaming arguments)
            if hasattr(message_chunk, "tool_calls") and message_chunk.tool_calls:
                # Only emit if we have a complete tool call with arguments
                tool_call = message_chunk.tool_calls[0]
                if (
                    tool_call.get("name")
                    and tool_call.get("args")
                    and tool_call.get("id")
                ):
                    return "tool_call", None, True
                else:
                    # Skip incomplete tool call chunks
                    return None, None, False

            # Check if content is a list (complex content with reasoning/function calls)
            if isinstance(content, list) and len(content) > 0:
                first_item = content[0]

                if isinstance(first_item, dict):
                    content_type = first_item.get("type")

                    # Reasoning content
                    if content_type == "reasoning":
                        reasoning_id = first_item.get("id")
                        # Check if reasoning has content (not just empty)
                        summary = first_item.get("summary", [])
                        if summary and len(summary) > 0:
                            # Use the ID from content, or fall back to stored ID
                            if not reasoning_id:
                                reasoning_id = getattr(
                                    self, "_current_reasoning_id", None
                                )
                            else:
                                # Store the ID for future chunks
                                self._current_reasoning_id = reasoning_id
                            return "reasoning_delta", reasoning_id, False

                        # Reasoning start - store the ID
                        if reasoning_id:
                            self._current_reasoning_id = reasoning_id
                        return "reasoning_start", reasoning_id, False

                    # Function call in content (for backward compatibility)
                    elif content_type == "function_call":
                        # Check if it has complete arguments
                        if first_item.get("name") and first_item.get("arguments"):
                            return "tool_call", None, True
                        # Skip incomplete function call chunks
                        return None, None, False

                    # Text content in list format
                    elif content_type == "text":
                        return "content_delta", "response_content", False

            # Simple string content (actual response text)
            elif isinstance(content, str) and content:
                return "content_delta", "response_content", False

            # Empty content (start of message)
            elif content == "" or (isinstance(content, list) and len(content) == 0):
                return "message_start", None, False

        # Default
        return "message_delta", None, False

    def _format_stream_event(self, message_chunk):
        """Format a message chunk into a structured streaming event"""
        event_type, accumulation_key, is_complete = self._classify_chunk(message_chunk)

        # Skip events that should not be emitted (like incomplete tool calls)
        if event_type is None:
            return None

        # Convert message to dict (same format as storage)
        message_dict = messages_to_dict([message_chunk])[0]

        # Build event
        event = {
            "event_type": event_type,
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "message": message_dict,
            "is_complete": is_complete,
            "run_id": self.run_id,
        }

        if "data" in message_dict and "additional_kwargs" in message_dict["data"]:
            raw_id = message_dict["data"].get("id", "")
            # AzureChatOpenAI chunks carry a lc_run- internal ID — use UUID instead
            msg_id = (
                raw_id
                if raw_id and not raw_id.startswith("lc_run-")
                else str(uuid.uuid4())
            )
            message_dict["data"]["additional_kwargs"].update(
                {"message_id": msg_id, "run_id": self.run_id}
            )
            # Backfill response_metadata["id"] for frontend consistency
            resp_meta = message_dict["data"].get("response_metadata")
            if isinstance(resp_meta, dict) and "id" not in resp_meta:
                resp_meta["id"] = msg_id

        # Normalize content to array format for frontend consistency.
        # AzureChatOpenAI streams content as a plain string; ChatOpenAI uses a list.
        data = message_dict.get("data", {})
        content = data.get("content")
        if isinstance(content, str) and content:
            data["content"] = [{"type": "text", "text": content, "index": 0}]

        # Add accumulation key for incremental content
        if accumulation_key:
            event["accumulation_key"] = accumulation_key

        return event

    async def run_with_streaming(
        self, message: HumanMessage, streaming_bus, session_id: str
    ):
        """Run the workflow with streaming support"""
        from libs.data_models.streaming.streaming_models import TextEvent

        # Turn-level latency clock. All "time to first X" marks are measured from
        # here (the moment the worker starts this turn) via _mark_turn, and summed
        # up in one [turn_timing] line at the end. See _mark_turn for the mapping.
        self._turn_t0 = time.perf_counter()
        self._turn_marks: dict = {}

        # Check if message already has run_id in additional_kwargs
        existing_run_id = message.additional_kwargs.get(
            "runId"
        ) or message.additional_kwargs.get("run_id")
        if not existing_run_id and self.run_id:
            message.additional_kwargs["run_id"] = self.run_id
        if "message_id" not in message.additional_kwargs:
            msg_id = message.id
            message.additional_kwargs["message_id"] = msg_id

        # First convert Decimals to floats to avoid JSON serialization errors
        json_safe_messages = convert_decimals_to_float(self.existing_messages)

        # Convert existing messages to LangChain format
        existing_langchain_messages = messages_from_dict(json_safe_messages)

        # Prepare all messages (existing + current)
        all_messages = existing_langchain_messages + [message]

        stream_config = apply_langfuse(
            self.config,
            session_id=session_id,
            user_id=self.user_id,
            run_id=self.run_id,
            trace_name="harness-agent",
            tags=["harness", self.tenant_id or "", self.source or ""],
            tenant_id=self.tenant_id,
        )

        try:
            async for message_chunk, _ in self.graph.astream(
                {"messages": all_messages}, stream_config, stream_mode="messages"
            ):
                # Format as streaming event
                event = self._format_stream_event(message_chunk)

                # Skip events that shouldn't be emitted (returns None)
                if event is None:
                    continue

                # Marks 2 & 3: first reasoning token vs first non-reasoning
                # (visible-text) token. first_token is whichever arrives first.
                # Only reasoning_delta carries an actual reasoning-summary token —
                # reasoning_start fires when the block opens with an empty summary
                # (no token yet), so marking on it would stamp the milestone early
                # and first-write-wins would then lock the wrong time in.
                event_type = event.get("event_type")
                if event_type == "reasoning_delta":
                    self._mark_turn("first_reasoning")
                    self._mark_turn("first_token")
                elif event_type == "content_delta":
                    self._mark_turn("first_content")
                    self._mark_turn("first_token")
                elif event_type == "tool_call":
                    self._mark_turn("first_tool_call")

                # Stream different types of content
                await streaming_bus.publish(session_id, event)

            # Get the final response and raw state
            snap = self.graph.get_state(self.config)
            state_values = snap.values
            messages_dict = messages_to_dict(state_values["messages"])
            # Add structured_data to the last AI message before returning.
            # _build_structured_data does blocking I/O (S3/DB refresh-log lookups,
            # tenant config reads); run it off the event loop so this post-run tail
            # doesn't freeze the worker for other concurrent sessions.
            if self.provider_user_id and messages_dict:
                structured_data = await asyncio.to_thread(
                    self._build_structured_data, self.provider_user_id
                )
                if structured_data:
                    await streaming_bus.publish(
                        session_id,
                        {
                            "event_type": "post_run_info",
                            "timestamp": int(
                                datetime.now(timezone.utc).timestamp() * 1000
                            ),
                            "session_id": session_id,
                            "thread_id": self.run_id,
                            "message": {
                                "type": "StructuredDataLogs",
                                "data": structured_data,
                            },
                            "run_id": self.run_id,
                        },
                    )
                    # Find the last AI message in this run and add structured_data to its additional_kwargs
                    for msg in reversed(messages_dict):
                        if msg.get("type") == "ai":
                            if "data" in msg and "additional_kwargs" in msg["data"]:
                                msg["data"]["additional_kwargs"]["structured_data"] = (
                                    structured_data
                                )
                            break

            # Scan tool messages for chart_data and emit each as a dedicated event.
            # Restrict to tool messages produced in THIS run: state_values["messages"]
            # is the full conversation history, so scanning all of it re-emits prior
            # turns' charts (re-stamped with the current run_id), which the frontend
            # cannot dedupe by run_id and renders as a duplicate chart on follow-up
            # turns. all_messages is the prefix passed into the graph this run.
            new_messages_dict = messages_dict[len(all_messages) :]
            for msg in new_messages_dict:
                if msg.get("type") == "tool":
                    chart_data = (
                        msg.get("data", {})
                        .get("additional_kwargs", {})
                        .get("chart_data")
                    )
                    if chart_data:
                        await streaming_bus.publish(
                            session_id,
                            {
                                "event_type": "chart_data",
                                "timestamp": int(
                                    datetime.now(timezone.utc).timestamp() * 1000
                                ),
                                "session_id": session_id,
                                "run_id": self.run_id,
                                "chart_data": chart_data,
                            },
                        )

            # Scan tool messages for html_card and emit as dedicated event.
            # Same scoping as chart_data above: only this run's tool messages.
            for msg in new_messages_dict:
                if msg.get("type") == "tool":
                    html_card = (
                        msg.get("data", {})
                        .get("additional_kwargs", {})
                        .get("html_card")
                    )
                    if html_card:
                        logger.info(
                            f"[html_card] Emitting html_card event ({len(html_card)} chars)"
                        )
                        await streaming_bus.publish(
                            session_id,
                            {
                                "event_type": "html_card",
                                "timestamp": int(
                                    datetime.now(timezone.utc).timestamp() * 1000
                                ),
                                "session_id": session_id,
                                "run_id": self.run_id,
                                "content": html_card,
                            },
                        )

            # Scan tool messages for map_card (Smart Routing / Territory Map) and
            # emit each as a dedicated event. Same this-run-only scoping as the
            # chart_data / html_card scans above (new_messages_dict), so a card
            # from a prior turn is not re-emitted on follow-up turns.
            for event in _map_card_events(new_messages_dict, session_id, self.run_id):
                await streaming_bus.publish(session_id, event)

            # Scan tool messages for target_list_card (Custom Target List) and
            # emit as a dedicated event. Same this-run-only scoping as the
            # chart_data / html_card / map_card scans above, so a card from a
            # prior turn is not re-emitted on follow-up turns.
            for event in _target_list_card_events(
                new_messages_dict, session_id, self.run_id
            ):
                await streaming_bus.publish(session_id, event)

            # Scan tool messages for table_data (render_table) and emit each
            # distinct table as a dedicated event, this-run-only like the scans
            # above, so a table from a prior turn is not re-emitted.
            for event in _table_card_events(new_messages_dict, session_id, self.run_id):
                await streaming_bus.publish(session_id, event)

            self._log_turn_timing()
            return messages_dict

        except Exception as e:
            # Capture full traceback with line numbers
            tb_str = traceback.format_exc()
            error_location = traceback.extract_tb(e.__traceback__)[-1]
            error_line = f"{error_location.filename}:{error_location.lineno}"

            logger.error(f"Error during agent execution at {error_line}: {e}")
            logger.error(f"Full traceback: {tb_str}")
            self._log_turn_timing()

            # Stream error if something goes wrong
            error_event = TextEvent(
                session_id=session_id,
                message_id=str(uuid.uuid4()),
                timestamp=int(datetime.now().timestamp() * 1000),
            )
            await streaming_bus.handle_session_run_streaming_status(
                session_id, "failed", existing_run_id
            )
            await streaming_bus.publish(session_id, error_event.model_dump())
            raise
