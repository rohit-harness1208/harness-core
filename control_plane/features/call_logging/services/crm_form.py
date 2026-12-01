"""The CRM v2 form: prefill overlays, embedded options and labels, draft merge,
edit context, and the session's rep/persona for a submit.

Copied from ``integrations/v2/routes/crm.py`` (the helpers with no HTTP in them;
the request handling stays in ``api/routes/call_logging.py``). Changes: the
session row, metadata and extract come from ``Conversations``
(``get_session_row``, ``session_metadata``); ``lookup_existing_call`` /
``lookup_session_extract`` are this feature's copies. The route calls them
through ``CrmForm`` (exported by name), whose methods look up this module's
functions when called, so one patch here covers both, as one module did before. The rep's user data
comes from the client's ``UserDirectory`` (client packs step 1).
"""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.call_log import CrmCallStatus
from control_plane.features.call_logging.services import session_facts
from control_plane.features.call_logging.services.lookup_existing_call import (
    lookup_existing_call,
    lookup_session_extract,
)
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


async def get_session_row(session_id: str) -> dict | None:
    """The session as ``session_repository.get_by_session_id_async`` returned it."""
    return await Conversations().get_session_row(session_id)


async def session_metadata(session_id: str, user: Any) -> dict:
    """``SessionService.get_session_metadata`` (through ``Conversations``)."""
    return await Conversations().get_session_metadata(session_id, user)


async def _rep_persona(tenant: str, provider_user_id: str) -> str | None:
    """Use the same cached seeder metadata as the TA gate for CRM persona."""
    if not provider_user_id:
        return None
    from control_plane.tenancy import client_user_directory

    data = (
        await asyncio.to_thread(
            client_user_directory(tenant).get_user_data, tenant, provider_user_id
        )
        or {}
    )
    persona = data.get("persona_code") or data.get("persona")
    return persona.strip().lower() if persona else None


async def _session_rep(session_id: str, fallback: str) -> str:
    """The rep who OWNS the call (Call2 OwnerId source) = the session's provider,
    not necessarily the drafter (HQ may draft on a rep's behalf). Falls back to the
    caller when the session has no provider on record."""
    try:
        s = await get_session_row(session_id)
        return (s or {}).get("providerUserId") or fallback
    except Exception:
        return fallback


async def _session_persona(tenant: str, session_id: str, ctx: Any) -> str:
    """Persona for submit/draft: resolved from the session's OWNING rep (same
    effective rep as ``_session_rep``), not ``ctx.persona`` (the caller's own
    identity/query-param resolution).

    ``ctx.persona`` is only correct here when the caller IS the rep. When HQ
    drafts on a rep's behalf, the initial GET-form request passes
    ``?provider_user_id=<rep>`` so ``ctx.persona`` resolves correctly for
    that request — but if a later submit/draft/stream call doesn't re-pass
    it, ``get_call_context`` falls back to the ADMIN's own identity, which
    typically has no persona mapping, silently defaulting to "os" (confirmed
    live: an MSL rep's Save & Submit built a bare OS-shaped Call2 with no
    Medical Discussion children). Re-resolving from the session's stored rep
    keeps this correct regardless of what the request itself carries."""
    effective_rep = await _session_rep(session_id, ctx.provider_user_id)
    return await _rep_persona(tenant, effective_rep) or ctx.persona


def _submit_action(context: dict) -> str:
    return (
        "Save & Submit" if (context or {}).get("status") == "Submitted_vod" else "Save"
    )


def _edit_context(tenant: str, session_id: str) -> dict:
    """If the session already has a saved call, return its stored record ids so the
    submit becomes an EDIT (ExternalWriter stamps each record's Id in its body). Empty dict
    for a fresh call. Best-effort — never blocks the submit."""
    existing = lookup_existing_call(tenant, session_id)
    if not (existing and existing.get("external_call_id")):
        return {}
    meta = existing.get("crm_metadata") or {}
    raw = meta.get("record_ids")
    try:
        ids = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        ids = {}
    # No per-child record map — either a legacy row, or (the common case) the
    # existing row was backfilled from the rep's confirmed Crm schedule, which
    # was never created by a Harness save and so has no record_ids of its own.
    # Deliberately NOT seeded with a placeholder ("call:0") parent entry here — a
    # real, live bug: write_envelope.py/reconcile.py match records by BUSINESS key
    # (attendee/account id — see reconcile.record_key), never positionally, so a
    # "call:0" guess almost never matches the CURRENT submission's own "call:
    # <account id>" key. The parent then gets sent as a fresh CREATE (no Id found
    # under the wrong key) while the SAME "call:0" entry — which DOES carry the
    # real, already-existing parent's Id — gets treated as "not covered by this
    # submission" and queued for DELETE, corrupting/duplicating the real record.
    # Confirmed live: this produced exactly that shape of guard-rail failure (a
    # spurious "del_0" targeting the real parent, alongside the parent itself
    # failing as if it didn't exist). Leaving ``ids`` empty here means the live
    # graph read below (SubmitPostCall._read_edit_graph, which the caller already
    # feeds ``existing_external_call_id`` for exactly this case — see the OR
    # Id = eid clause in existing_call_graph_soql) is the ONLY source of truth
    # for finding this record; it computes real business keys because it reads
    # the record's own actual Account_vod__c back from Salesforce, unlike this
    # best-effort seed which can only ever guess.
    # existing_status lets the submit skip the save write and flip directly when the
    # call is already SAVED in CRM (see SubmitPostCall.direct_submit).
    # existing_external_call_id lets the live edit-graph read find a call that never
    # carries our Medforce stamp (e.g. a rep-confirmed scheduled call, not created by
    # Harness) — matched by its literal Id instead.
    return {
        "existing_status": existing.get("status"),
        "existing_record_ids": ids,
        "existing_external_call_id": existing["external_call_id"],
    }


@asynccontextmanager
async def _timed_stage(stage: str, *, tenant: str, session_id: str):
    """Diagnostic-only timing around one form-load stage (temporary —
    investigating a QA report of ~18s form loads vs ~4s locally, to see which
    stage the extra time is actually in rather than guessing). Purely
    additive: never changes behavior, only logs."""
    started = time.perf_counter()
    try:
        yield
    finally:
        logger.info(
            "[crm.form] stage=%s duration=%.3fs tenant=%s session_id=%s",
            stage,
            time.perf_counter() - started,
            tenant,
            session_id,
        )


def _product_notes_by_id(product_messages: dict | None) -> dict[str, str]:
    """{product_id: note} for every product THIS session's own facts have a note
    for — snapshotted before the CRM hydrate overlay can replace product_messages
    with an earlier conversation's notes."""
    return {
        pid: entry["note"]
        for pid, entry in (product_messages or {}).items()
        if isinstance(entry, dict) and entry.get("note")
    }


def _overlay_fresh_product_notes(values: dict, baseline_notes: dict[str, str]) -> None:
    """This session's own per-product Conversation Note always wins over CRM's —
    a rep re-touching an already-Saved/Planned call is talking about it again
    right now, so THIS note is the current one, not whatever an earlier
    conversation said. Key messages/reactions are untouched (CRM stays
    authoritative there); only the note text is overwritten, and only for
    products this session actually has a fresh note for."""
    if not baseline_notes:
        return
    product_messages = values.get("product_messages")
    if not isinstance(product_messages, dict):
        return
    for pid, note in baseline_notes.items():
        if pid in product_messages and isinstance(product_messages[pid], dict):
            product_messages[pid]["note"] = note


def _overlay_fresh_products(
    values: dict, baseline_products: list, baseline_product_messages: dict
) -> None:
    """Union in any product THIS session's own extract resolved that isn't already
    in the CRM's scheduled Detailed Products — e.g. a rep discussing Inlexzo on a
    call originally planned for other products. detailed_products/hydrate.py's
    CRM overlay only knows the call's originally-scheduled products, so without
    this a genuinely-discussed-but-unscheduled product silently vanishes from the
    form. Appended (not replacing CRM's list) — the rep may still have covered
    the originally-scheduled products too. Each newly-added product's own note
    (if this session captured one) rides along, since it has no CRM
    product_messages entry to inherit one from."""
    if not baseline_products:
        return
    detailed_products = values.get("detailed_products")
    if not isinstance(detailed_products, list):
        detailed_products = list(detailed_products or [])
    existing_ids = set(detailed_products)
    fresh_ids = [pid for pid in baseline_products if pid not in existing_ids]
    if not fresh_ids:
        return
    values["detailed_products"] = detailed_products + fresh_ids
    product_messages = values.get("product_messages")
    if not isinstance(product_messages, dict):
        product_messages = {}
    for pid in fresh_ids:
        if pid not in product_messages and pid in baseline_product_messages:
            product_messages[pid] = baseline_product_messages[pid]
    if product_messages:
        values["product_messages"] = product_messages


# Our lifecycle status at which the call is locked → the form is view-only.
# (DRAFT / SAVED / PLANNED / PROCESSING remain editable.)
_LOCKED_STATUS = CrmCallStatus.SUBMITTED

# Modal/header title driven by the call's lifecycle status (server-driven — the FE
# just renders it). A brand-new call (no row yet) is a draft being prepared.
_TITLE_BY_STATUS = {
    CrmCallStatus.SAVED: "Saved in CRM",
    CrmCallStatus.SUBMITTED: "Submitted to CRM",
    CrmCallStatus.PLANNED: "Planned call",
}


def _title_for(existing: dict | None) -> str:
    """Header title for the form, from the call's status (defaults to Draft in CRM)."""
    status = (existing or {}).get("status") if existing else None
    return _TITLE_BY_STATUS.get(status, "Draft in CRM")


def _merge_draft_values(values: dict, existing: dict | None) -> dict:
    """Overlay a locally-SAVED draft's field values on top of the hydrated baseline
    (session facts, plus the live CRM read for a planned/previously-saved call) —
    the draft represents the rep's most recent UNSYNCED edits, so it wins wherever
    it has a value; anything it doesn't cover falls through to the baseline
    unchanged. Works the same for both scenarios: an unplanned call has no CRM
    baseline to overlay onto (draft becomes the values outright), a planned call's
    live-CRM baseline is only overridden where the rep has actually edited.

    Skipped once the call is SUBMITTED (locked/view-only) — at that point the real
    CRM record is the only truth; replaying a stale draft over it would be wrong,
    and the form is read-only anyway.

    Also skipped when the draft is STALE — i.e. the row's own ``updated_at`` (bumped
    by ANY outbound write, draft-save or real submit) is meaningfully newer than the
    draft's own ``saved_at`` snapshot. That means a real CRM write (e.g. a Submit
    made through a different path, or a rep-confirmed scheduled call syncing in)
    happened AFTER this draft was captured — the draft is now describing a past
    state the CRM has since superseded, and replaying it would silently regress
    already-correct hydrated values (e.g. resurrecting an HCP id that was an
    unresolved MDM id at draft time but has since been properly saved to CRM)."""
    if not existing or existing.get("status") == _LOCKED_STATUS:
        return values
    draft = (existing.get("crm_metadata") or {}).get("draft") or {}
    draft_values = draft.get("form_values")
    if not draft_values:
        return values
    if _draft_is_stale(draft, existing):
        return values
    return {**values, **draft_values}


def _draft_is_stale(draft: dict, existing: dict) -> bool:
    saved_at = draft.get("saved_at")
    updated_at = existing.get("updated_at")
    if not saved_at or not updated_at:
        return False
    try:
        saved_dt = datetime.fromisoformat(saved_at)
    except (TypeError, ValueError):
        return False
    if saved_dt.tzinfo is None:
        saved_dt = saved_dt.replace(tzinfo=timezone.utc)
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    # A tolerance for the draft-save's own write (draft.saved_at and the row's
    # updated_at are set in the same transaction, so they can differ by a hair).
    return (updated_at - saved_dt) > timedelta(seconds=5)


def _attach_existing_call(
    envelope: dict, existing: dict | None, record_url: str | None = None
) -> None:
    """If this session already has a CRM call logged, tell the FE: surface its
    external_call_id + status + a "View in CRM" deep-link so the FE can show the saved
    call (for saved/planned/submitted) and pass the id back on the next save/submit."""
    if existing and existing.get("external_call_id"):
        envelope["existing_call"] = {
            "external_call_id": existing["external_call_id"],
            "status": existing.get("status"),
            "record_url": record_url,
            "updated_at": (
                existing["updated_at"].isoformat()
                if existing.get("updated_at")
                else None
            ),
        }


def _apply_status_mode(envelope: dict, existing: dict | None) -> None:
    """A submitted call is VIEW-ONLY: drop the commit actions and flag read_only so
    the FE renders a locked view. Everything else stays editable."""
    read_only = bool(existing and existing.get("status") == _LOCKED_STATUS)
    envelope["read_only"] = read_only
    if read_only:
        envelope["actions"] = []
        envelope.pop("operation", None)
        envelope.pop("label", None)


# field id → the rep-scoped CRM source whose result is embedded as that field's
# DEFAULT options at load. The fields themselves are searchable (options_source =
# hcp_search / hco_search) so a rep can type past these defaults into the full
# directory; these just pre-fill the common (aligned) case so the dropdown isn't
# empty on open.
_REP_SCOPED_DEFAULTS = {
    "account": "aligned_hcps",  # the rep's territory HCPs
    "hco": "aligned_hcos",  # the rep's territory HCOs (HCO-first flow)
}


async def _embed_primary_narrowed_hco(
    services,
    tenant: str,
    values: dict,
    is_existing_crm_call: bool,
    envelope: dict,
    persona: str | None = None,
) -> None:
    """A call already Planned/Saved in CRM with a marked primary HCP: `hco`'s
    default options are that HCP's real "Location" candidates (see reads.py's
    ``parent_hcos`` — verified live against a real UAT1 record), not the rep's
    whole territory. A fresh draft, or an existing call with no marked
    primary, keeps the full rep-aligned list (a rep might need any org) —
    unchanged, via `_embed_rep_options` below. The primary can't change once a
    call is locked this way (see `primary_locked` on `account`), so this only
    needs to run once, at load.

    Deliberately NOT intersected with the rep's aligned territory — the two
    real signals behind this (a primary-franchise Account field, and
    Affiliation_vod__c "Affiliated With" rows) are already HCP-specific real
    data; adding a territory filter is unverified and risks narrowing to
    nothing if it's wrong."""
    primary_hcp = values.get("primary_hcp") if is_existing_crm_call else None
    if not primary_hcp:
        return
    field = next((f for f in envelope.get("fields", []) if f.get("id") == "hco"), None)
    if not field or field.get("options"):
        return
    try:
        options = await services.get_crm_options.execute(
            tenant, "parent_hcos", {"hcp_ids": [primary_hcp], "persona": persona}
        )
    except Exception:
        return
    if options:
        field["options"] = options


async def _embed_rep_options(services, tenant: str, rep: str, envelope: dict) -> None:
    """Embed each rep-scoped field's aligned default list (``account`` ->
    aligned_hcps, ``hco`` -> aligned_hcos). Run concurrently, not one field
    fully awaited before the next starts: each of these now does its own
    live-CRM territory query + batched Address_vod__c enrichment (see
    CrmReadsAdapter._with_address_enrichment), so a sequential for-loop here
    meant a large territory paid the FULL cost of the account field, then the
    FULL cost of the hco field, stacked back-to-back (measured live: ~6.7s
    total for a rep aligned to one client's ~391-account territory).
    Concurrent execution turns that into roughly max(account, hco) instead of
    their sum. Per-field failures stay isolated -- one field's exception
    doesn't affect the other's result, same as the old try/except-per-field
    behavior."""
    if not rep:
        return
    fields = [
        field
        for field in envelope.get("fields", [])
        if _REP_SCOPED_DEFAULTS.get(field.get("id")) and not field.get("options")
    ]
    if not fields:
        return

    async def _fetch(field: dict) -> list[dict] | None:
        source = _REP_SCOPED_DEFAULTS[field["id"]]
        started = time.perf_counter()
        try:
            result = await services.get_crm_options.execute(
                tenant, source, {"provider_user_id": rep}
            )
            logger.info(
                "[crm.embed_rep_options] field=%s source=%s duration=%.3fs "
                "count=%d (tenant=%s)",
                field.get("id"),
                source,
                time.perf_counter() - started,
                len(result or []),
                tenant,
            )
            return result
        except Exception:
            logger.warning(
                "[crm] Failed to embed aligned default options for field=%s "
                "(tenant=%s, duration=%.3fs)",
                field.get("id"),
                tenant,
                time.perf_counter() - started,
                exc_info=True,
            )
            return None

    results = await asyncio.gather(*(_fetch(field) for field in fields))
    for field, options in zip(fields, results):
        if options:
            field["options"] = options


# DB-backed option sources embedded as a full list at load — the FE renders them
# directly (no fetch). Detailed Products = the REP's Detailing Priority
# (My_Setup_Products), filtered to their own franchise (persona_mapping) — a
# multi-franchise tenant (e.g. one client's oncology: bladder/lung/heme) must not show
# every rep the same product list.
# customer_type_options joins it 2026-10-05: the five Customer Type selects are
# plain (non-searchable, non-dependent) picklists, so on a VIEW-ONLY render the
# FE does no option fetch at all and would fall back to String(value) — printing
# the stored value ("Infusion Staff") instead of iConnect's label ("Dir
# Infusion/ Staff"), the exact mismatch this went live to fix. Embedding server
# side fixes the read-only path and lets the editable one skip its fetch too
# (initialOptionLoads bails when options are already present).
_EMBEDDED_OPTION_SOURCES = ("detail_products", "customer_type_options")


# Fields whose hydrated saved value→label pairs get merged into their own
# `options` (see _merge_saved_labels). Every one of these is SEARCHABLE — its
# embedded options are only defaults (the rep's aligned accounts) or nothing at
# all, so a saved value outside those defaults has no label to render without
# this. `joint_interaction_number` (ABS) is the extreme case: it has NO embedded
# defaults whatsoever (options come only from typing a query), so its saved
# value rendered as a bare Salesforce Id on an editable reopen until it was
# added here — the read_only branch below never fires for an editable call.
_SAVED_LABEL_FIELDS = (
    "account",
    "hco",
    "rep_attendees",
    "address",
    "detailed_products",
    "joint_interaction_number",
)


def _merge_saved_labels(envelope: dict, display_options: dict, field_ids) -> None:
    """Union the hydrated saved value→label pairs into each field's ``options`` so a
    searchable field renders names for selections outside the embedded (aligned)
    defaults — e.g. an out-of-alignment HCP/HCO on an edited call."""
    for field in envelope.get("fields", []):
        saved = (
            display_options.get(field.get("id"))
            if field.get("id") in field_ids
            else None
        )
        if not saved:
            continue
        by_value = {o["value"]: o for o in field.get("options") or [] if o.get("value")}
        for opt in saved:
            # Merge (not replace): saved label/value win, but a key the saved echo
            # doesn't carry (e.g. an aligned option's ``subtitle``) survives instead
            # of being silently dropped on a value collision.
            by_value[opt["value"]] = {**by_value.get(opt["value"], {}), **opt}
        field["options"] = list(by_value.values())


def _embed_extracted_hco_label(values: dict, facts: dict, envelope: dict) -> None:
    """A session-extract-resolved ``hco`` can point at a parent org that isn't
    itself Territory2-assigned in Crm (e.g. a corporate/professional-association
    parent one or more levels above any territory-aligned account) — so it never
    appears in the ``hco`` field's embedded (territory-aligned) options, and a
    select-style field with a value absent from its own options renders as
    unselected/blank. ``_merge_saved_labels`` already fixes this for an
    EXISTING/edited CRM call (labels come from the CRM's own hydrated values);
    this covers the FRESH draft case, where the only place we have a display name
    for the resolved id is the extraction itself (``site_name``).

    ``site_name`` comes from the primary HCP, so an HCO-only call has none. Adds
    nothing then — an id-as-label option here would stop
    ``_embed_local_draft_labels`` from naming the id from external_crm_mappings."""
    hco_id = values.get("hco")
    if not hco_id or not facts.get("site_name"):
        return
    field = next((f for f in envelope.get("fields", []) if f.get("id") == "hco"), None)
    if not field:
        return
    options = field.get("options") or []
    if any(o.get("value") == hco_id for o in options):
        return
    field["options"] = options + [{"value": hco_id, "label": facts["site_name"]}]


def _embed_extracted_product_labels(
    values: dict, product_labels: dict, envelope: dict, display_options: dict
) -> None:
    """Same gap as ``_embed_extracted_hco_label``, for ``detailed_products``: a
    value can reach here with no matching options entry — the rep's live
    Detailing Priority catalog is queried independently in BuildPrefill (to
    resolve this session's own brands -> ids) and again here
    (``_embed_option_sources``), and ``_merge_saved_labels``'s CRM echo only
    covers a product that already has a saved Call2 child. Falls back to the
    label BuildPrefill's own catalog read resolved the id from, so the rep sees
    (and can remove, via MultiSelectReorder's per-row ✕) a real product name
    instead of a bare Crm id.

    Also mirrored into ``display_options`` (mutated in place) — a SUBMITTED call
    is always read_only, and the view-only branch below embeds display_options
    verbatim as the FE's sole label source for that render, bypassing
    ``field["options"]`` entirely."""
    ids = values.get("detailed_products") or []
    if not ids:
        return
    field = next(
        (f for f in envelope.get("fields", []) if f.get("id") == "detailed_products"),
        None,
    )
    if not field:
        return
    options = field.get("options") or []
    known = {o.get("value") for o in options}
    missing = [pid for pid in ids if pid not in known]
    if not missing:
        return
    added = [{"value": pid, "label": product_labels.get(pid) or pid} for pid in missing]
    field["options"] = options + added
    saved = display_options.get("detailed_products") or []
    saved_known = {o.get("value") for o in saved}
    display_options["detailed_products"] = saved + [
        a for a in added if a["value"] not in saved_known
    ]


# Multiselect/select fields whose value is a real CRM (Salesforce) id, resolvable
# by reverse lookup against external_crm_mappings — the same table that resolved
# it to that id to begin with, whether via the rep's alignment or a directory search.
_LOCAL_DRAFT_LABEL_FIELDS = ("account", "hco", "rep_attendees")


def _embed_local_draft_labels(identity, values: dict, envelope: dict) -> None:
    """Backfill display names for account/hco/co-attendee ids a local draft holds
    that aren't already covered by this field's options (embedded defaults,
    ``_merge_saved_labels``, or ``_embed_extracted_hco_label``) — the gap
    ``_embed_extracted_hco_label`` documents but only covers for ``hco``. Without
    this, reopening a session with a locally-SAVED (never CRM-synced) draft that
    picked an account/co-attendee outside the rep's default option list renders
    that selection as the raw Salesforce id instead of its name. No-op per id if
    the mapping lookup itself fails or finds nothing (falls back to the id, same
    as before this existed)."""
    if not identity:
        return
    for field in envelope.get("fields", []):
        field_id = field.get("id")
        if field_id not in _LOCAL_DRAFT_LABEL_FIELDS:
            continue
        value = values.get(field_id)
        ids = value if isinstance(value, list) else ([value] if value else [])
        options = field.get("options") or []
        known = {o.get("value") for o in options}
        missing = [i for i in ids if i and i not in known]
        if not missing:
            continue
        added = []
        for mid in missing:
            try:
                mapping = identity.mapping_by_provider_id(mid)
            except Exception:
                mapping = None
            added.append(
                {"value": mid, "label": (mapping or {}).get("provider_name") or mid}
            )
        field["options"] = options + added


async def _embed_addresses(services, tenant: str, values: dict, envelope: dict) -> None:
    """Load the explicit primary HCP and selected HCO addresses."""
    primary_hcp = values.get("primary_hcp")
    hco = values.get("hco")
    # Safeguard for a single-HCP call with no organization and no explicit
    # primary marked yet. The address field scopes its options to primary_hcp
    # (+ hco) on both this server-side embed and the FE, and primary_hcp carries
    # NO auto-default (call_type.effective_primary_hcp: "nobody is primary until
    # explicitly marked"). So a lone-HCP, no-HCO call would load zero address
    # options until the rep clicks "Make primary" just to pick an address. One
    # attendee is the UNAMBIGUOUS address owner, so resolve options against it
    # here. Deliberately scoped to this function's option list ONLY — we do NOT
    # write values["primary_hcp"]; the no-implicit-primary invariant must survive
    # to submit (composite/builder.py + validate.py both depend on it). Multiple
    # attendees with no mark stay ambiguous and are NOT guessed, which is the
    # whole point of dropping the old account[0] behaviour.
    if not primary_hcp and not hco:
        accounts = values.get("account") or []
        if isinstance(accounts, str):
            accounts = [accounts]
        if len(accounts) == 1:
            primary_hcp = accounts[0]
    if not (primary_hcp or hco):
        return
    field = next(
        (f for f in envelope.get("fields", []) if f.get("id") == "address"), None
    )
    if not field or field.get("options"):
        return
    try:
        options = await services.get_crm_options.execute(
            tenant, "hcp_addresses", {"account_id": primary_hcp, "hco": hco}
        )
    except Exception:
        logger.exception(
            "Failed to fetch hcp_addresses options for tenant=%s account_id=%s hco=%s",
            tenant,
            primary_hcp,
            hco,
        )
        return
    if options:
        field["options"] = options


async def _embed_option_sources(
    services, tenant: str, rep: str, envelope: dict, persona: str | None = None
) -> None:
    """Fetch and inline the options for every _EMBEDDED_OPTION_SOURCES field.

    ``persona`` scopes the RecordType-dependent sources (customer_type_options);
    detail_products ignores it and keys off ``rep`` instead. Cached per source so
    the five Customer Type fields cost ONE picklist call, not five."""
    cache: dict[str, list] = {}
    for field in envelope.get("fields", []):
        source = field.get("options_source")
        if source not in _EMBEDDED_OPTION_SOURCES or field.get("options"):
            continue
        if source in cache:
            field["options"] = cache[source]
            continue
        try:
            options = await services.get_crm_options.execute(
                tenant, source, {"provider_user_id": rep, "persona": persona}
            )
        except Exception:
            continue
        if options:
            cache[source] = options
            field["options"] = options


def _action_params(payload: dict) -> dict:
    """Only the documented status action parameter is client-controlled."""
    params = payload.get("params")
    return (
        {"status": params["status"]}
        if isinstance(params, dict) and "status" in params
        else {}
    )


class CrmForm:
    """The form helpers the CRM routes call, by name.

    Each method looks up this module's function when called, so patching
    ``crm_form.<function>`` (as the copied tests do) reaches both the route
    and the helpers that call each other here, as one module did before."""

    LOCKED_STATUS = _LOCKED_STATUS
    SAVED_LABEL_FIELDS = _SAVED_LABEL_FIELDS

    @staticmethod
    def action_params(*args: Any, **kwargs: Any) -> Any:
        return _action_params(*args, **kwargs)

    @staticmethod
    def apply_status_mode(*args: Any, **kwargs: Any) -> Any:
        return _apply_status_mode(*args, **kwargs)

    @staticmethod
    def attach_existing_call(*args: Any, **kwargs: Any) -> Any:
        return _attach_existing_call(*args, **kwargs)

    @staticmethod
    def edit_context(*args: Any, **kwargs: Any) -> Any:
        return _edit_context(*args, **kwargs)

    @staticmethod
    def embed_addresses(*args: Any, **kwargs: Any) -> Any:
        return _embed_addresses(*args, **kwargs)

    @staticmethod
    def embed_extracted_hco_label(*args: Any, **kwargs: Any) -> Any:
        return _embed_extracted_hco_label(*args, **kwargs)

    @staticmethod
    def embed_extracted_product_labels(*args: Any, **kwargs: Any) -> Any:
        return _embed_extracted_product_labels(*args, **kwargs)

    @staticmethod
    def embed_local_draft_labels(*args: Any, **kwargs: Any) -> Any:
        return _embed_local_draft_labels(*args, **kwargs)

    @staticmethod
    def embed_option_sources(*args: Any, **kwargs: Any) -> Any:
        return _embed_option_sources(*args, **kwargs)

    @staticmethod
    def embed_primary_narrowed_hco(*args: Any, **kwargs: Any) -> Any:
        return _embed_primary_narrowed_hco(*args, **kwargs)

    @staticmethod
    def embed_rep_options(*args: Any, **kwargs: Any) -> Any:
        return _embed_rep_options(*args, **kwargs)

    @staticmethod
    def merge_draft_values(*args: Any, **kwargs: Any) -> Any:
        return _merge_draft_values(*args, **kwargs)

    @staticmethod
    def merge_saved_labels(*args: Any, **kwargs: Any) -> Any:
        return _merge_saved_labels(*args, **kwargs)

    @staticmethod
    def overlay_fresh_product_notes(*args: Any, **kwargs: Any) -> Any:
        return _overlay_fresh_product_notes(*args, **kwargs)

    @staticmethod
    def overlay_fresh_products(*args: Any, **kwargs: Any) -> Any:
        return _overlay_fresh_products(*args, **kwargs)

    @staticmethod
    def product_notes_by_id(*args: Any, **kwargs: Any) -> Any:
        return _product_notes_by_id(*args, **kwargs)

    @staticmethod
    def rep_persona(*args: Any, **kwargs: Any) -> Any:
        return _rep_persona(*args, **kwargs)

    @staticmethod
    def session_persona(*args: Any, **kwargs: Any) -> Any:
        return _session_persona(*args, **kwargs)

    @staticmethod
    def session_rep(*args: Any, **kwargs: Any) -> Any:
        return _session_rep(*args, **kwargs)

    @staticmethod
    def submit_action(*args: Any, **kwargs: Any) -> Any:
        return _submit_action(*args, **kwargs)

    @staticmethod
    def timed_stage(*args: Any, **kwargs: Any) -> Any:
        return _timed_stage(*args, **kwargs)

    @staticmethod
    def title_for(*args: Any, **kwargs: Any) -> Any:
        return _title_for(*args, **kwargs)

    @staticmethod
    def get_session_row(*args: Any, **kwargs: Any) -> Any:
        return get_session_row(*args, **kwargs)

    @staticmethod
    def lookup_existing_call(*args: Any, **kwargs: Any) -> Any:
        return lookup_existing_call(*args, **kwargs)

    @staticmethod
    def lookup_session_extract(*args: Any, **kwargs: Any) -> Any:
        return lookup_session_extract(*args, **kwargs)

    @staticmethod
    def session_metadata(*args: Any, **kwargs: Any) -> Any:
        return session_metadata(*args, **kwargs)

    @staticmethod
    def facts_from_metadata(*args: Any, **kwargs: Any) -> Any:
        return session_facts.extract(*args, **kwargs)

    @staticmethod
    def facts_from_extract(*args: Any, **kwargs: Any) -> Any:
        return session_facts.from_extract(*args, **kwargs)
