"""Build the turn's context and what the agent reads from it.

Copied from ``libs/workflow/agent.py`` (``HarnessAgent``): the constructor's
context fields and ``_resolve_selected_user_persona``; the pre-call focus
(``_pre_selected_context_from_session_metadata``); the system prompt built once
per run (``_call_model``'s memoised render); the prompt-cache key
(``_prompt_cache_key``); and the data-freshness rows
(``_build_structured_data`` and its helpers). Changes: functions of the
context instead of agent methods; the generic refresh-log rows read the refresh
log through the ``refresh_logs`` lookup the caller hands in (the dataset
refresh log belongs to analytics), else none.

Earlier changes, kept: the system prompt comes from the client pack's prompt
provider through the extension registry (``tenancy.get_extensions``); the
client's data-freshness rows come from its pack's ``StructuredDataRefresh``
point; the selected user's persona comes from the client pack's
``UserDirectory`` (``selected_user_persona``): the pack named exactly the
tenant (a name that is not a client's raises ``ModuleNotFoundError``, still
caught); a pack without the lookup keeps the given persona. The prompt-cache
key's fallback tenant (no tenant on the context) is the deployment's
(``tenant_key()``).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from langchain_core.messages import SystemMessage
from libs.data_models.workflow.workflow_models import DATA_SOURCE_MAPPING
from libs.logging.logging import get_logger

from control_plane.agent.context.models import AgentContext, StructuredDataRefresh
from control_plane.prompts.base import RenderedPrompt
from control_plane.prompts.context import Channel
from control_plane.prompts.provider import BasePromptProvider
from control_plane.tenancy import (
    TenantConfigSource,
    UserDirectory,
    client_extensions,
    client_pack_extensions,
    get_extensions,
    tenant_key,
)
from control_plane.tenancy.domain.optional_kwargs import optional_kwargs

logger = get_logger(__name__)

# Looks up refresh-log rows by doc id (``{doc_id: {...} | None}``).
RefreshLogs = Callable[[list], dict]


# ---------- the context ----------


def build_context(request: Any) -> AgentContext:
    """The turn's context from a ``RunRequest`` (the old constructor's fields)."""
    session_metadata = request.session_metadata
    # The data tenant; pack lookups by it pick the deployment's own pack.
    tenant_id = request.tenant_id or tenant_key()
    context = AgentContext(
        session_id=request.session_id or str(uuid.uuid4()),
        thread_id=request.thread_id or str(uuid.uuid4()),
        tenant_id=tenant_id,
        session_type=(request.session_type or "text").lower(),
        run_id=request.run_id,
        user_id=request.user_id,
        provider_user_id=request.provider_user_id,
        user_role=request.user_role,
        user_email=request.user_email,
        source=request.source,
        client_system_prompt=request.client_system_prompt,
        # Chat session metadata (FE ``options.metadata``); carries the rep's
        # device/map location for the Smart Routing tools. Coerced to a dict so
        # the no-location / malformed-payload path stays graceful (lat/lng → None).
        session_metadata=session_metadata if isinstance(session_metadata, dict) else {},
        existing_messages=request.existing_messages or [],
    )
    context.persona = resolve_selected_user_persona(
        tenant_id, request.provider_user_id, request.user_persona
    )
    return context


def resolve_selected_user_persona(
    tenant_id: str, provider_user_id: Optional[str], fallback_persona: Optional[str]
) -> Optional[str]:
    if provider_user_id:
        # A client without the lookup keeps the given persona, as the old
        # by-path import did for a missing module or function: an unknown
        # client (ImportError) or a pack without a UserDirectory
        # (MissingExtension, a LookupError).
        try:
            directory = client_pack_extensions(tenant_id).get(UserDirectory)
        except (ImportError, AttributeError, LookupError):
            return fallback_persona
        # Errors raised by the lookup itself are handled as the old call's:
        # ImportError / AttributeError keep the given persona, others raise.
        try:
            persona = directory.selected_user_persona(
                tenant_id,
                provider_user_id,
                default_persona=fallback_persona or "tam",
            )
            if persona is not None:
                return persona
        except (ImportError, AttributeError):
            pass
    return fallback_persona


def pre_selected_context_from_session_metadata(metadata):
    """Read the rep's pre-call focus — the HCP/account whose directory flashcard
    they opened this session from — out of chat session metadata.

    Same ``options.metadata`` channel as the device coords; the frontend
    attaches it to the OPENING message only, so a later turn legitimately has none
    and the rep is free to ask about someone else.

    Returns ``None`` for a missing key, a non-dict payload, or non-dict metadata, so
    a malformed request degrades to the pre-existing ask-who behaviour instead of
    raising during prompt assembly.
    """
    md = metadata if isinstance(metadata, dict) else {}
    payload = md.get("pre_selected_context")
    return payload if isinstance(payload, dict) and payload else None


def pre_selected_context(context: AgentContext) -> Optional[dict]:
    """The HCP/account this session was opened from, if any."""
    return pre_selected_context_from_session_metadata(context.session_metadata)


# ---------- the prompt ----------


def prompt_cache_key(context: AgentContext) -> str:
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
            context.tenant_id or tenant_key(),
            context.source or "chat",
            context.provider_user_id or "anon",
            "focus" if pre_selected_context(context) else "nofocus",
        ]
    )


class SystemPrompt:
    """The turn's system prompt, rendered once per run.

    A caller-supplied ``client_system_prompt`` is used as is. Otherwise the
    client's chat agent prompt, from its pack (the extension registry),
    rendered with the rep's focus: core's base plus what the pack appends
    (``prompts.agent``). The prompt is turn-invariant, so it is built on the
    first model call and reused across the round-trips (the agent loops
    agent->tools->agent, calling the model N+1 times; rebuilding re-ran the
    ~7s rep_context HCP-card query on QA).

    A runtime with its own skills support reads the session's skills from
    ``skill_files`` and the prompt without core's skills catalog
    (``message(with_skills_catalog=False)``).
    """

    def __init__(self, context: AgentContext) -> None:
        self.context = context
        self.rendered: Optional[RenderedPrompt] = None
        self.prompt_context: Optional[Any] = None
        self._text: Optional[str] = None

    @property
    def cached(self) -> Optional[str]:
        return self._text

    def _provider(self) -> BasePromptProvider:
        return get_extensions().get(BasePromptProvider)

    def message(self, with_skills_catalog: bool = True) -> SystemMessage:
        if self.context.client_system_prompt:
            return SystemMessage(self.context.client_system_prompt)
        if self._text is None:
            provider = self._provider()
            self.prompt_context = provider.build_context(
                self.context.provider_user_id,
                self.context.tenant_id,
                Channel.CHAT,
                focus=pre_selected_context(self.context),
            )
            self.rendered = provider.render("pre_call", self.prompt_context)
            self._text = self.rendered.text
        catalog = self.rendered.skills_catalog if self.rendered else ""
        if not with_skills_catalog and catalog:
            return SystemMessage(self._text.replace(f"\n\n{catalog}", "", 1))
        return SystemMessage(self._text)

    def skill_files(self) -> dict[str, str]:
        """The session's skills as ``SKILL.md`` texts, by name (none for a
        caller-supplied prompt)."""
        if self.context.client_system_prompt:
            return {}
        if self.prompt_context is None:
            self.message()
        return self._provider().skill_files(self.prompt_context)

    def for_model(self) -> RenderedPrompt:
        """The prompt the model is built (and traced) with."""
        return self.rendered or RenderedPrompt(
            text=self.context.client_system_prompt or "",
            variant="client_system_prompt",
        )


# ---------- the data-freshness rows ----------


def structured_data_refresh_log(tam_user_id: str, refresh_logs: Optional[RefreshLogs]):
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

    if not doc_ids or len(doc_ids) == 0 or refresh_logs is None:
        return {}
    return refresh_logs(doc_ids)


def file_display_name(filename: str) -> str:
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


def tenant_structured_data_builder(tenant_id: Optional[str]):
    """Return tenant-specific structured data metadata builder if available.

    The tenant's pack answers the ``StructuredDataRefresh`` point (looked up
    with the tenant as given, like the old by-path import); a pack without
    it gives None silently, as a missing old module did, and any other
    failure building it is logged as a warning and gives None.
    """
    if not tenant_id:
        return None

    try:
        source = client_pack_extensions(tenant_id).get(StructuredDataRefresh, None)
    except Exception as exc:
        logger.warning(
            "Failed importing tenant structured data builder for %s: %s",
            tenant_id,
            exc,
        )
        return None
    if source is None:
        return None

    builder = getattr(source, "build_structured_data_metadata", None)
    return builder if callable(builder) else None


def tenant_config_safe(tenant_id: Optional[str]) -> dict:
    """Fetch this tenant's config, returning ``{}`` when unavailable."""
    if not tenant_id:
        return {}
    try:
        return (
            client_extensions(tenant_id)
            .get(TenantConfigSource)
            .get_tenant_config(tenant_id)
            or {}
        )
    except (LookupError, ValueError, TypeError) as e:
        logger.debug("No tenant config provider or structured_data_display: %s", e)
        return {}


def build_structured_data(
    context: AgentContext,
    provider_user_id: str,
    refresh_logs: Optional[RefreshLogs] = None,
) -> list:
    """Build structured data from refresh logs"""
    if not provider_user_id:
        return []

    try:
        tenant_builder = tenant_structured_data_builder(context.tenant_id)
        if tenant_builder is not None:
            # session_id goes ONLY to builders that declare it, so a tenant that
            # has not opted in keeps a byte-identical call. A builder may use it
            # to scope caching to one chat: the UI dedupes these entries by
            # doc_id and keeps the FIRST, so a value recomputed mid-session is
            # discarded anyway — the meaningful refresh boundary is a new chat.
            extra = optional_kwargs(tenant_builder, session_id=context.session_id)
            return tenant_builder(
                provider_user_id=provider_user_id,
                tenant_id=context.tenant_id,
                persona=context.persona,
                include_tenant_config=True,
                **extra,
            )

        tenant_config = tenant_config_safe(context.tenant_id)

        # Legacy CSV-era filtered refresh logs. DB-backed tenants (e.g.
        # ClientA) have no such CSVs, so this lookup only emits "No refresh log"
        # warnings and adds post-run latency. Gate it behind an opt-out flag
        # (default on to preserve behavior for any tenant that relies on it).
        refresh_logs_by_doc = {}
        if tenant_config.get("structured_data_csv_refresh_enabled", True):
            fetched = structured_data_refresh_log(provider_user_id, refresh_logs)
            if isinstance(fetched, dict):
                refresh_logs_by_doc = fetched

        # Transform refresh_logs from object to array of objects
        structured_data = []
        for doc_id, log_data in refresh_logs_by_doc.items():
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

            display_name = file_display_name(filename)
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


__all__ = [
    "SystemPrompt",
    "build_context",
    "build_structured_data",
    "file_display_name",
    "pre_selected_context",
    "pre_selected_context_from_session_metadata",
    "prompt_cache_key",
    "resolve_selected_user_persona",
    "structured_data_refresh_log",
    "tenant_config_safe",
    "tenant_structured_data_builder",
]
