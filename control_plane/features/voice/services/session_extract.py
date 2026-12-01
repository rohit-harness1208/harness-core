"""Run the config-driven extractor and persist to session_extracts.

Best-effort by contract — never raises into the caller (a failed extract must not
break the end-of-call pipeline). Called at the first pass, right after the run is
saved (the transcript + tool calls are available then).

Copied from ``libs/session_extract/runner.py`` and ``engine.py``. Changes:

- The system prompt and each field's instruction come from the client pack's
  prompt provider (``get_session_extract_prompt``), byte for byte the engine's
  ``{{TOKEN}}``-resolved text (tested in the client pack). The form's field
  structure (types, ``from_tool``) is the client's ``session_extract*.json``,
  which used to be read from the client's old folder by path and now comes from
  its pack's ``SessionExtractForms`` (the same files and lookup order; a tenant
  that is not a client, or a client without forms, has none, as before).
- The model comes from the LLM gateway (use case ``session_extract``, the
  client's vendor), request parity with the old ``_build_llm`` tested in
  connectors/llm. A ``model`` pinned in the JSON is refused (it is a model
  override in the client's config now); no shipped config pins one.
- The user message is the shared ``session_extract_input`` (same text as the old
  ``_format_input``, tested).
- The extract and the CRM call mirror are written through the conversations and
  call_logging features (same SQL, same non-blocking handling).
"""

import asyncio
import copy
import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage
from libs.logging.logging import get_logger

from control_plane.connectors.llm import LlmGateway
from control_plane.features.call_logging import CallLogEntry, CallLogging
from control_plane.features.conversations import Conversations
from control_plane.features.voice.domain.session_extract_schema import (
    build_schema,
    tool_sourced_names,
)
from control_plane.features.voice.extension_points import SessionExtractForms
from control_plane.prompts.base import RenderedPrompt
from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.session_input import session_extract_input
from control_plane.tenancy import (
    client_extensions,
    get_extensions,
    get_tenant_context,
)

logger = get_logger(__name__)

USE_CASE = "session_extract"

# Provider string used consistently across the Crm CRM log (crm_call_records,
# reconcile_call_status) — mirrors ``reconcile_call_status._PROVIDER``.
_PROVIDER = "crm-salesforce"

# ``<rep_schedule>``'s ``<call status="...">`` strips the CRM's ``_vod`` suffix
# (it's meant for voice/LLM consumption), so map the short forms directly rather
# than reusing ``from_crm_status`` (which expects "Saved_vod" etc.).
_SHORT_STATUS = {"Planned": "PLANNED", "Saved": "SAVED", "Submitted": "SUBMITTED"}


# The rep's local day for a session. US Eastern, the same default the CRM layer
# uses when a rep's own timezone is unknown (clienta crm_v2.datetimes.DEFAULT_REP_TZ).
SESSION_DATE_TZ = ZoneInfo("America/New_York")


class PinnedModel(ValueError):
    """A ``session_extract*.json`` names its own model."""


def session_date_from_epoch_ms(epoch_ms: int | float | str | None) -> str | None:
    """The rep's local ISO date for a voice session's start (``epoch_ms`` is the
    VAPI ``timestamp``), in ``SESSION_DATE_TZ``; None when the timestamp is
    missing or unparseable."""
    if epoch_ms in (None, ""):
        return None
    try:
        started = datetime.fromtimestamp(float(epoch_ms) / 1000, tz=timezone.utc)
        return started.astimezone(SESSION_DATE_TZ).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


# ── config ────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def load_config(tenant: str, persona: str | None = None) -> dict | None:
    """The tenant's session_extract config (cached), or None if it has none.

    A persona whose extraction schema diverges from the tenant's default (e.g.
    MSL vs. OS/FRM's shared ``session_extract.json``) gets its own
    ``session_extract_<persona>.json``, tried first; any persona without one
    (or no persona at all) falls back to the shared file — so adding a
    persona-specific config is additive and never touches other personas.

    The files are the client pack's (``SessionExtractForms``). A blank tenant,
    or one that is not a client, has no files, as its folder did not exist."""
    try:
        extensions = client_extensions(tenant)
    except (ValueError, ModuleNotFoundError):
        return None
    forms = extensions.get(SessionExtractForms, None)
    return forms.get_form(persona) if forms is not None else None


def _with_instructions(config: dict, instructions: dict) -> dict:
    """``config`` with each field's instruction replaced by the pack's text."""
    config = copy.deepcopy(config)
    for path, text in instructions.items():
        node = config["fields"]
        for key in path:
            node = node[int(key)] if isinstance(node, list) else node[key]
        node["instruction"] = text
    return config


def _prompt_provider(tenant_id: str) -> BasePromptProvider:
    """The deployment's client prompt provider (seam for tests)."""
    return get_extensions().get(BasePromptProvider)


def _gateway() -> LlmGateway:
    return LlmGateway.for_client(get_tenant_context().config)


# ── extraction ────────────────────────────────────────────────────────────
async def extract(
    tenant: str,
    messages: list | str,
    context: dict | None = None,
    persona: str | None = None,
    sub_tas: list[str] | None = None,
) -> dict | None:
    """Run the tenant's extraction over the session's messages → payload (or None
    if the tenant has no config). ``sub_tas`` (the rep's sub-therapeutic areas)
    picks the therapeutic area whose reference text — e.g. its brand roster —
    the prompt carries."""
    config = load_config(tenant, persona)
    if not config:
        logger.info("[session_extract] no config for tenant=%s — skipping", tenant)
        return None
    if config.get("model"):
        raise PinnedModel(
            "session_extract config pins a model; set it as the client's "
            "session_extract model override instead"
        )

    system_prompt, instructions = _prompt_provider(tenant).get_session_extract_prompt(
        persona, sub_tas
    )
    schema = build_schema(_with_instructions(config, instructions))
    user_content = session_extract_input(messages, (context or {}).get("session_date"))
    # No trace metadata is attached, as before (the old call had none).
    prompted = _gateway().chat_model(
        USE_CASE, RenderedPrompt(text=system_prompt, variant=USE_CASE)
    )
    result = await prompted.model.with_structured_output(schema).ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_content)]
    )
    payload = result if isinstance(result, dict) else dict(result or {})
    payload = payload if isinstance(payload, dict) else {}

    # Guardrail: ids must come from the tool-call data — null any from_tool value the
    # model produced that isn't present in the run's tool results.
    tool_text = _collect_tool_text(messages)
    if tool_text:
        _null_unverified(payload, tool_sourced_names(config), tool_text)
    return payload


# ── id guardrail ───────────────────────────────────────────────────────────
def _collect_tool_text(messages: list | str) -> str:
    """The concatenated text of the run's TOOL messages (results). Tool results may
    be JSON *or* formatted text (e.g. "<hcp_info_...> clienta_id: 7776865 ..."), so we
    substring-match against this blob rather than exact-matching parsed leaves."""
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = (msg.get("role") or msg.get("type") or "").lower()
        is_tool = (
            role in ("tool", "function") or "tool_call_id" in msg or "tool_calls" in msg
        )
        if is_tool:
            parts.append(json.dumps(msg, default=str, ensure_ascii=False))
    return "\n".join(parts)


def _null_unverified(node: Any, names: set[str], tool_text: str) -> None:
    """Recursively null any ``from_tool`` field whose value isn't present anywhere in
    the tool-result text (i.e. an id the model produced that no tool actually returned)."""
    if isinstance(node, dict):
        for key, value in list(node.items()):
            if (
                key in names
                and isinstance(value, str)
                and value
                and value not in tool_text
            ):
                node[key] = None
            else:
                _null_unverified(value, names, tool_text)
    elif isinstance(node, list):
        for item in node:
            _null_unverified(item, names, tool_text)


# ── run and store ───────────────────────────────────────────────────────────
def _rep_sub_tas(provider_user_id: str | None, tenant_id: str) -> list[str] | None:
    """The rep's sub-therapeutic areas (persona_mapping.sub_tas) — picks the
    therapeutic area whose brand roster the extraction prompt carries. Best-effort:
    None on any lookup failure, which falls back to the default TA."""
    if not provider_user_id:
        return None
    try:
        from libs.database.user_repository import get_sub_tas_by_provider_user_id

        return get_sub_tas_by_provider_user_id(provider_user_id, tenant_id)
    except Exception as exc:
        logger.warning(
            "[session_extract] sub_tas lookup failed for %s: %s", provider_user_id, exc
        )
        return None


async def run_and_store(
    session_id: str,
    tenant_id: str,
    messages: list | str,
    user_id: str | None = None,
    provider_user_id: str | None = None,
    known_account_hco_id: str | None = None,
    known_account_hco_level: str | None = None,
    known_hcp_ids: list[str] | None = None,
    persona: str | None = None,
    session_date: str | None = None,
) -> None:
    """Extract from the run's messages (transcript + tool calls) → session_extracts.

    ``known_account_hco_id`` overrides the extracted ``account.hco_id`` when
    the caller already resolved the rep's picked HCO with certainty (a real
    directory id via ``resolve_site_by_id``) — this bypasses the summary
    LLM's own inference for that one field, which can be inconsistent when
    the picked account happens to match a picked HCP's own registered site
    (see ``end_of_call.py``'s call site for the full rationale). ``None``
    leaves the LLM's own extraction untouched, identical to today's
    behavior.

    ``known_account_hco_level`` is that same picked account's OPAL level as a
    bare digit (e.g. ``"5"``), stored as ``account.hco_level`` — the field
    ``feature_extractor.build_output_record`` reads for the PCFE account
    entry's level. Only written together with ``known_account_hco_id`` and
    only when present: with no level the key stays absent, as before.

    ``known_hcp_ids`` guarantees each id is present in the extracted
    ``hcps[]`` when the caller already knows the rep pre-picked that HCP by
    a real directory id (before the call even started) — the LLM's own
    ``hcps[]`` extraction is instructed to record "each distinct HCP the rep
    met with", which the transcript may never state explicitly for a
    pre-picked HCP the rep was never re-asked to confirm. A known id already
    present in the LLM's own output is left untouched (it got there some
    other way); a missing one is appended with its other fields left null
    rather than guessed. ``None``/``[]`` leaves the LLM's own extraction
    untouched.

    ``persona`` selects a persona-specific extraction schema (e.g. "MSL")
    when the tenant has one (see ``load_config``); ``None`` uses the
    tenant's shared schema, identical to today's behavior.

    ``session_date`` (ISO, the rep's local date of the voice session — see
    ``session_date_from_epoch_ms``) lets the extraction resolve the relative
    dates the rep says ("yesterday", "on the 12th"). ``None`` keeps the old
    behaviour (no date context).
    """
    try:
        payload = await extract(
            tenant_id,
            messages,
            {"session_id": session_id, "session_date": session_date},
            persona=persona,
            # Sync DB read — off the event loop so the processor isn't blocked.
            sub_tas=await asyncio.to_thread(_rep_sub_tas, provider_user_id, tenant_id),
        )
        if not payload:
            return
        if known_account_hco_id:
            account = payload.get("account") or {}
            account["hco_id"] = known_account_hco_id
            # Never keep an LLM-written level next to the forced id.
            account.pop("hco_level", None)
            if known_account_hco_level:
                account["hco_level"] = str(known_account_hco_level)
            payload["account"] = account
        if known_hcp_ids:
            hcps = payload.get("hcps") or []
            existing_ids = {h.get("hcp_id") for h in hcps if h.get("hcp_id")}
            for hcp_id in known_hcp_ids:
                if hcp_id not in existing_ids:
                    hcps.append(
                        {
                            "hcp_id": hcp_id,
                            "hcp_name": None,
                            "specialty": None,
                            "site_id": None,
                            "site_name": None,
                        }
                    )
            payload["hcps"] = hcps
        Conversations().upsert_session_extract(
            session_id,
            payload,
            user_id=user_id,
            provider_user_id=provider_user_id,
            tenant_id=tenant_id,
        )
        logger.info("[session_extract] stored extract for session=%s", session_id)
    except Exception as e:
        logger.warning(
            "[session_extract] failed for session=%s (non-blocking): %s", session_id, e
        )
        return

    await _backfill_crm_call_record(tenant_id, payload, provider_user_id)


async def _backfill_crm_call_record(
    tenant_id: str, payload: dict, provider_user_id: str | None
) -> None:
    """If the rep confirmed a scheduled CRM call (``call.external_call_id``),
    upsert an inbound ``crm_call_records`` row for it — a mirror of the
    pre-existing CRM call, same as an inbound sync would produce."""
    call = (payload or {}).get("call") or {}
    external_call_id = call.get("external_call_id")
    if not external_call_id:
        return
    try:
        meta = dict(call.get("external_call_metadata") or {})
        raw_status = meta.pop("status", None)
        entry = CallLogEntry(
            tenant=tenant_id,
            provider=_PROVIDER,
            direction="inbound",
            external_call_id=external_call_id,
            provider_user_id=provider_user_id,
            status=_SHORT_STATUS.get(raw_status, raw_status),
            call_datetime=meta.pop("datetime", None) or meta.pop("date", None),
            crm_metadata={"crm_status": raw_status, **meta},
        )
        await CallLogging().upsert_inbound_call(entry)
        logger.info(
            "[session_extract] backfilled crm_call_records for external_call_id=%s",
            external_call_id,
        )
    except Exception as e:
        logger.warning(
            "[session_extract] crm_call_records backfill failed for "
            "external_call_id=%s (non-blocking): %s",
            external_call_id,
            e,
        )
