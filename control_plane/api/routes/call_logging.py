"""``/v2/integrations/crm``: the provider-agnostic CRM v2 form, options and submit.

Copied from ``integrations.v2.routes.crm``. Same paths, methods, status codes and
bodies. Changes: ``CurrentUser`` (behind the ``protected`` group) instead of
``get_required_user``; the form helpers with no HTTP in them live in
``features/call_logging/services/crm_form.py`` and are called through
``CrmForm`` (exported by name); the session row and metadata come from
``Conversations`` through it; ``TENANT_NAME`` / ``ENVIRONMENT`` come from
Settings. The guards that answer with an HTTP error stay here unchanged.
TEMPORARY: ``libs.feature_flagging`` (client packs, phase 10).

Original docstring: thin HTTP: resolve the call context (tenant, persona,
variant), dispatch to a use-case, return JSON. The context dependency is a seam
that tests and the app override.
"""

import time
from dataclasses import dataclass

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from libs.commons.sse.emitter import SseEmitter, run_streamed
from libs.database import user_repository
from libs.logging.logging import get_logger
from libs.sentry.capture import capture_exception

from control_plane.auth import User, is_crm_admin
from control_plane.auth.dependencies import CurrentUser
from control_plane.config import get_settings
from control_plane.features.call_logging import (
    CrmCallStatus,
    CrmEvent,
    CrmForm,
    GetCrmOptions,
    Severity,
    UnknownProvider,
    build_notifier,
    resolve_crm,
    safe_notify,
)
from control_plane.tenancy import FlagLookupError, session_flags, tenant_key

logger = get_logger(__name__)

crm_v2_router = APIRouter(prefix="/v2/integrations/crm", tags=["crm-v2"])


class CrmV2LookupError(HTTPException):
    """Eligibility is unknown: callers must not interpret this as a v1 rollout.

    Copied from ``libs/feature_flagging/feature_flagging.py`` (same status,
    detail and header); tenancy's ``FlagLookupError`` is answered with it.
    """

    def __init__(self):
        super().__init__(
            status_code=503,
            detail="CRM availability could not be checked. Please retry.",
            headers={"Retry-After": "5"},
        )


async def is_crm_v2_enabled(tenant: str, email: str, **kwargs) -> bool:
    """``session_flags.is_crm_v2_enabled`` with the old 503 for a lookup error."""
    try:
        return await session_flags.is_crm_v2_enabled(tenant, email, **kwargs)
    except FlagLookupError as exc:
        raise CrmV2LookupError() from exc.__cause__


@dataclass
class CallContext:
    tenant: str
    persona: str
    variant: str = "default"
    provider_user_id: str = ""  # the effective rep (self, or the HQ-selected rep)
    enforce_rep_identity: bool = False


async def get_call_context(
    user: CurrentUser,
    provider_user_id: str | None = Query(default=None),
    request: Request = None,
) -> CallContext:
    session_id = request.path_params.get("session_id") if request else None
    if not session_id:
        return await _resolve_call_context(provider_user_id, user)

    # A persisted call owns its rep identity. Never let the viewing admin or a
    # query-string override select a different rep for the eligibility check.
    try:
        session = await CrmForm.get_session_row(session_id)
    except Exception as exc:
        raise CrmV2LookupError() from exc
    if not session or session.get("deletedAt"):
        raise HTTPException(status_code=404, detail="CRM session not found")
    rep = session.get("providerUserId")
    if not isinstance(rep, str) or not rep.strip():
        raise HTTPException(status_code=404, detail="CRM session has no assigned rep")
    rep = rep.strip()
    if not is_crm_admin(user.role):
        owner = getattr(user, "sub", None) or getattr(user, "id", None)
        if not owner or session.get("userId") != owner:
            raise HTTPException(status_code=404, detail="CRM session not found")
        if rep.lower() != (user.provider_user_id or "").lower():
            raise HTTPException(
                status_code=404, detail="CRM rep does not match the call"
            )

    ctx = await _resolve_call_context(rep, user)
    ctx.enforce_rep_identity = True
    return ctx


async def get_reference_call_context(
    user: CurrentUser,
    provider_user_id: str | None = Query(default=None),
) -> CallContext:
    """Explicit dependency for reference reads that do not access a rep's calls."""
    return await _resolve_call_context(
        provider_user_id, user, allow_admin_reference=True
    )


async def _resolve_call_context(
    provider_user_id: str | None,
    user: User,
    *,
    allow_admin_reference: bool = False,
) -> CallContext:
    """Resolve (tenant, persona, effective rep) for the authenticated caller,
    gated by the per-tenant ``crm_v2_<tenant>`` flag.

    Tenant is the deployment's data tenant (``tenant_key()``). The
    **effective rep** is normally the caller; an HQ/admin caller may draft on a
    rep's behalf by passing ``?provider_user_id=<rep>`` (honoured only for admin
    roles). Persona is resolved from that effective rep. Overridden in tests."""
    tenant = tenant_key()
    is_admin = is_crm_admin(user.role)
    rep_id = (
        provider_user_id
        if (is_admin and isinstance(provider_user_id, str) and provider_user_id)
        else user.provider_user_id
    ) or (user.email if not is_admin else "")

    selected_rep = provider_user_id if isinstance(provider_user_id, str) else None
    # The session dependency supplies the saved rep for existing calls; other
    # requests use self or an explicit HQ selection. Resolve TA for that rep.
    scoped_rep = selected_rep if is_admin else (rep_id or user.email)
    identity = (selected_rep or "") if is_admin else user.email
    if not (allow_admin_reference and is_admin) and not await is_crm_v2_enabled(
        tenant,
        identity,
        is_admin=is_admin,
        provider_user_id=scoped_rep,
        raise_on_error=True,
    ):
        raise HTTPException(
            status_code=404, detail="CRM v2 is not enabled for this user"
        )
    persona = await CrmForm.rep_persona(tenant, rep_id) or "os"
    return CallContext(
        tenant=tenant,
        persona=persona,
        provider_user_id=rep_id,
        enforce_rep_identity=not is_admin or bool(selected_rep),
    )


def _require_matching_rep(ctx: CallContext, rep: str) -> None:
    """Existing call reads must not switch away from the rep whose TA was checked."""
    if ctx.enforce_rep_identity and rep.lower() != ctx.provider_user_id.lower():
        raise HTTPException(status_code=404, detail="CRM rep does not match the call")


async def _notify_submit_failure(
    services, tenant: str, session_id: str, context: dict, action: str, exc: Exception
) -> None:
    """Observe (never alter) an exception escaping a submit. The caller re-raises
    unchanged; safe_notify guarantees this neither raises nor exceeds its timeout.

    - A guard's 4xx HTTPException (call locked, admin in prod, unknown provider) →
      one submit.guard_blocked warning. Expected rejection: no Sentry.
    - Anything else → log + Sentry + one submit.unhandled_exception. Sentry is
      captured here explicitly because the streaming route's exceptions never reach
      the framework integration (run_streamed turns them into an SSE error event);
      for the plain route Sentry's dedupe drops the second capture."""
    blocked = isinstance(exc, HTTPException) and exc.status_code < 500
    if blocked:
        logger.warning(
            "[crm] %s blocked for session %s: %s %s",
            action,
            session_id,
            exc.status_code,
            exc.detail,
        )
    else:
        logger.error(
            "[crm] %s failed for session %s: %r", action, session_id, exc, exc_info=exc
        )
        try:
            capture_exception(
                exc,
                tags={"component": "crm_v2_submit", "tenant": tenant},
                contexts={"crm_submit": {"session_id": session_id, "action": action}},
            )
        except Exception:  # Sentry must never mask the original exception
            pass
    try:
        if blocked:
            event = CrmEvent(
                kind="submit.guard_blocked",
                severity=Severity.WARN,
                tenant=tenant,
                session_id=session_id,
                actor=(context or {}).get("rep"),
                title="Post-Call CRM Submit Blocked",
                facts={"Action": action, "HTTP Status": str(exc.status_code)},
                error=str(exc.detail),
            )
        else:
            event = CrmEvent(
                kind="submit.unhandled_exception",
                severity=Severity.ERROR,
                tenant=tenant,
                session_id=session_id,
                actor=(context or {}).get("rep"),
                title="Post-Call CRM Submit Failed",
                facts={"Action": action, "Exception": type(exc).__name__},
                error=str(exc) or repr(exc),
            )
    except Exception as e:  # never mask the original exception
        logger.error("[crm] submit-failure notification build failed: %r", e)
        return
    # services is None when resolve_crm itself failed — fall back to the same
    # env-configured notifier it would have built.
    notifier = (
        build_notifier() if services is None else getattr(services, "notifier", None)
    )
    await safe_notify(notifier, event)


def _services(provider: str, tenant: str):
    try:
        return resolve_crm(provider, tenant)
    except UnknownProvider:
        raise HTTPException(status_code=400, detail=f"Unknown CRM provider: {provider}")


def _ensure_not_locked(tenant: str, session_id: str) -> None:
    """Reject save/submit if the session's call is already Submitted (locked).
    Authoritative server-side guard — the FE hides the buttons, but we don't trust
    that. Crm also locks the record, but we fail early with a clear message."""
    existing = CrmForm.lookup_existing_call(tenant, session_id)
    if existing and existing.get("status") == CrmForm.LOCKED_STATUS:
        raise HTTPException(
            status_code=409,
            detail="This call is already submitted and can no longer be edited.",
        )


def _ensure_admin_not_writing_in_prod(user: User) -> None:
    """Admins must never write real data to a PROD CRM — testing/support
    capability, not a production one. Mirrors the same rule already applied
    to v1 (see integrations/routes/integration.py)."""
    logger.info(f"_ensure_admin_not_writing_in_prod ROLE: {user.role}")
    if get_settings().crm.environment == "prod" and user.role != "user":
        raise HTTPException(
            status_code=403,
            detail="Admins can't submit calls to CRM in production.",
        )


@crm_v2_router.post("/{provider}/call-type/resolve")
async def resolve_call_type(
    provider: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_reference_call_context),
):
    """Engine passthrough: current selection (HCO / HCPs / products) → Call Type.
    The FE holds no derivation logic — it forwards the selection (plus the
    call's read-only `items_dropped`, so a call that already has a real
    dropped Sample keeps its "with Sample" Call Type here too) and renders the
    returned `call_type` into its read-only field."""
    services = _services(provider, ctx.tenant)
    return services.resolve_call_type.execute(
        payload.get("hco"),
        payload.get("hcp_ids", []),
        payload.get("product_ids", []),
        payload.get("items_dropped"),
    )


@crm_v2_router.get("/{provider}/{session_id}/form")
async def get_form(
    user: CurrentUser,
    provider: str,
    session_id: str,
    ctx: CallContext = Depends(get_call_context),
):
    """Server-driven form for a post-call session.

    Reads the session's conversation-extracted facts, prefills the persona form,
    and returns structure + values in one call. The OS field set is always
    complete — facts we can't derive just render empty. HQ users draft on a rep's
    behalf via ``?provider_user_id=<rep>`` (resolved in ``get_call_context``)."""
    request_start = time.perf_counter()
    services = _services(provider, ctx.tenant)
    metadata = await CrmForm.session_metadata(session_id, user)
    facts = CrmForm.facts_from_metadata(metadata)
    # The draft belongs to the session's rep — use that for prefill (territory,
    # etc.) so it resolves whether the rep or an HQ user opens the session, falling
    # back to the effective caller.
    rep = metadata.get("tam_user_id") or ctx.provider_user_id or ""
    _require_matching_rep(ctx, rep)
    # Prefer the canonical, guard-railed session_extracts payload when present — it's
    # the authoritative post-call extract (correct products, per-product notes, mode),
    # unlike the older conversation metadata. Falls back to metadata facts otherwise.
    extract_row = CrmForm.lookup_session_extract(session_id)
    if extract_row and extract_row.get("payload"):
        facts = CrmForm.facts_from_extract(extract_row["payload"], metadata=metadata)
        rep = extract_row.get("provider_user_id") or rep
    _require_matching_rep(ctx, rep)
    # sub_tas (e.g. Lung, for MSL's Proactive MUN gating) isn't a CRM field — it's
    # acme's own persona_mapping row for the session's rep, resolved the same
    # way persona itself is in get_call_context. Not overwritten if session facts
    # already carried one (they never do today, but this stays a fallback, not a
    # forced override).
    if rep and not facts.get("sub_tas"):
        facts = {
            **facts,
            "sub_tas": user_repository.get_sub_tas_by_provider_user_id(rep, ctx.tenant),
        }
    existing = CrmForm.lookup_existing_call(ctx.tenant, session_id)
    # Keep our status in sync with the CRM: the rep may have changed the call outside
    # Harness (e.g. submitted it directly in iConnect). Refresh from the live CRM so a
    # call submitted elsewhere renders view-only here. Best-effort — never blocks.
    if existing and existing.get("external_call_id"):
        async with CrmForm.timed_stage(
            "reconcile_call_status", tenant=ctx.tenant, session_id=session_id
        ):
            refreshed = await services.reconcile_call_status.execute(
                ctx.tenant, existing, session_id
            )
        if refreshed:
            existing["status"] = refreshed
    # Base values always come from the session's own extracted facts (duration,
    # channel, products, notes — nothing on a bare pre-existing call has these).
    async with CrmForm.timed_stage(
        "build_prefill", tenant=ctx.tenant, session_id=session_id
    ):
        values = await services.build_prefill.execute(
            ctx.tenant, facts, rep, ctx.persona
        )
    # This session's own extract-resolved product id -> catalog label (see
    # build_prefill._resolve_products) — internal, never reaches the FE. Consumed
    # below by CrmForm.embed_extracted_product_labels as a fallback for a product with no
    # options entry yet (fresh discovery this session, or unioned in by
    # CrmForm.overlay_fresh_products) so it never renders as a bare Crm id.
    fresh_product_labels = values.pop("_product_labels", None) or {}
    display_options = {}
    if existing and existing.get("external_call_id"):
        # Overlay the CRM's ACTUAL saved values on top — a Harness-created call's
        # hydrate is comprehensive and wins outright (for a SUBMITTED call, that
        # now includes the fields it found EMPTY — see the owned_keys merge below;
        # before that it only won for keys it emitted); a call linked from outside
        # Harness (e.g. a rep-confirmed scheduled call) only has a few fields set,
        # so this only overrides those, and the session's own facts fill the rest.
        # Exception: the per-product Conversation Note — THIS session's own note
        # always wins over whatever's in CRM (a rep re-touching an already-Saved
        # call is talking about it again right now; the CRM's note is what an
        # EARLIER conversation said, not this one). Key messages/reactions still
        # come from CRM as normal.
        #
        # Both overlays are SKIPPED once the call is SUBMITTED (locked/view-only)
        # — same rule CrmForm.merge_draft_values applies below, for the same reason: the
        # real CRM record is the only truth at that point. Without this, a
        # product the rep deliberately deselected before submitting (so it's
        # correctly absent from CRM's own Call2_Detail children) would still get
        # unioned back into the read-only view from this session's own transcript
        # extraction, which never forgets a brand was mentioned — making an
        # already-submitted call falsely APPEAR to include something that was
        # never actually written to CRM.
        locked = existing.get("status") == CrmForm.LOCKED_STATUS
        baseline_notes = CrmForm.product_notes_by_id(values.get("product_messages"))
        # Snapshot BEFORE the overlay — this session's own extract-resolved product
        # ids (e.g. a rep discussing Inlexzo on a call originally scheduled for
        # other products), which the CRM hydrate below would otherwise wipe out
        # entirely (detailed_products comes exclusively from the CRM's already-
        # scheduled Call2_Detail children — see hydrate.py — with no awareness of
        # what was actually discussed).
        baseline_products = list(values.get("detailed_products") or [])
        baseline_product_messages = dict(values.get("product_messages") or {})
        async with CrmForm.timed_stage(
            "hydrate_existing_call", tenant=ctx.tenant, session_id=session_id
        ):
            hydrated = await services.hydrate_existing_call.execute(
                ctx.tenant, session_id, existing["external_call_id"], ctx.persona
            )
        if hydrated and hydrated.get("values"):
            # On a SUBMITTED call the CRM record is the only truth (same rule the
            # two overlays below already apply, for the same reason), so drop any
            # prefilled value for a field hydrate actually CONSIDERED — even one it
            # found empty in CRM. A plain dict merge can't do this on its own: it
            # only overrides keys hydrate EMITS, and hydrate compacts empties away,
            # so "CRM says empty" and "hydrate never looked" arrive identical and
            # the session's guess survives onto a record that doesn't have it.
            #
            # Live-reported 2026-10-20 (QA, session e735f785-…): a call submitted
            # with no HCO reopened showing "Location: 02 Wound Care" — prefill had
            # inferred the HCP's parent org and nothing contradicted it.
            #
            # Scoped to `locked` deliberately. On an unlocked draft the documented
            # design is the opposite — "the session's own facts fill the rest" — and
            # clearing owned-but-empty fields there would wipe legitimately
            # prefilled address/channel/expense data off a Saved call the rep is
            # still editing.
            if locked:
                owned = set(hydrated.get("owned_keys") or ())
                values = {k: v for k, v in values.items() if k not in owned}
            values = {**values, **hydrated["values"]}
            display_options = hydrated.get("options") or {}
        if not locked:
            CrmForm.overlay_fresh_product_notes(values, baseline_notes)
            CrmForm.overlay_fresh_products(
                values, baseline_products, baseline_product_messages
            )
    values = CrmForm.merge_draft_values(values, existing)
    # A call already Planned or Saved in CRM locks the primary HCP in the form the
    # persona builds — see os_form.py/frm_form.py. The Organization stays editable
    # either way. Submitted is excluded (already fully read-only via
    # CrmForm.apply_status_mode below, and its own value/CRM-sync concerns don't apply the
    # same way); a bare local draft (no external_call_id yet) isn't locked either,
    # since there's no real CRM record yet for the primary HCP to conflict with.
    # Internal marker only, popped by the form builder before it reaches the values
    # returned to the FE.
    form_input_values = dict(values)
    if (
        existing
        and existing.get("external_call_id")
        and existing.get("status")
        in (
            CrmCallStatus.PLANNED,
            CrmCallStatus.SAVED,
        )
    ):
        form_input_values["_is_existing_crm_call"] = True
    envelope = services.get_form_definition.execute(
        ctx.persona, ctx.variant, form_input_values
    )
    # A call already Planned/Saved in CRM with a marked primary HCP: Location
    # (`hco`) options narrow to that HCP's real candidates — verified live
    # against a real UAT1 record (see reads.py's parent_hcos union) — instead
    # of the rep's whole territory. Must run BEFORE CrmForm.embed_rep_options, which
    # only fills `hco` when no options are set yet.
    async with CrmForm.timed_stage(
        "embed_primary_narrowed_hco", tenant=ctx.tenant, session_id=session_id
    ):
        await CrmForm.embed_primary_narrowed_hco(
            services,
            ctx.tenant,
            values,
            "_is_existing_crm_call" in form_input_values,
            envelope,
            ctx.persona,
        )
    # Embed rep-scoped options (aligned_hcps / aligned_hcos) at load: they depend on
    # the session's rep, not on any field the FE can pass, so resolve them here and
    # inline them onto the field — otherwise the FE's rep-less /options call returns
    # [] and the account/HCO dropdowns are empty (or render bare ids).
    async with CrmForm.timed_stage(
        "embed_rep_options", tenant=ctx.tenant, session_id=session_id
    ):
        await CrmForm.embed_rep_options(services, ctx.tenant, rep, envelope)
    async with CrmForm.timed_stage(
        "embed_option_sources", tenant=ctx.tenant, session_id=session_id
    ):
        await CrmForm.embed_option_sources(
            services, ctx.tenant, rep, envelope, ctx.persona
        )
    async with CrmForm.timed_stage(
        "embed_addresses", tenant=ctx.tenant, session_id=session_id
    ):
        await CrmForm.embed_addresses(services, ctx.tenant, values, envelope)
    record_url = (
        services.build_record_link.execute(ctx.tenant, existing.get("external_call_id"))
        if existing
        else None
    )
    CrmForm.attach_existing_call(envelope, existing, record_url)
    CrmForm.apply_status_mode(envelope, existing)
    envelope["title"] = CrmForm.title_for(existing)
    # account / hco / rep_attendees are SEARCHABLE — their embedded options are just
    # the rep's ALIGNED defaults (or empty for reps). An edited call can hold accounts
    # OUTSIDE alignment, whose labels aren't in those defaults, so they'd render as raw
    # Crm ids. Merge the hydrated saved value→label pairs into each field's `options`
    # (the FE uses them as a label cache) — union so aligned defaults AND the saved
    # out-of-alignment picks both resolve.
    CrmForm.merge_saved_labels(envelope, display_options, CrmForm.SAVED_LABEL_FIELDS)
    # Safety net for a value CrmForm.merge_saved_labels couldn't cover (a fresh draft with
    # no existing CRM call, so no `display_options` to merge from) — backfill the
    # hco option from the extraction's own site_name. No-op if already present.
    CrmForm.embed_extracted_hco_label(values, facts, envelope)
    # Same gap as CrmForm.embed_extracted_hco_label above, for detailed_products: a value
    # this session's own extraction resolved (or CrmForm.overlay_fresh_products unioned in
    # from an earlier extract) can still be missing an options entry — e.g. the
    # rep's live Detailing Priority catalog is read independently here
    # (CrmForm.embed_option_sources) and in BuildPrefill, and a CRM-linked call's echoed
    # labels (CrmForm.merge_saved_labels) only cover products that already have a saved
    # Call2 child. Without this, such a value renders as a bare Crm id with no
    # visible label AND no toggle pill to deselect it by (see
    # MultiSelectReorder.tsx's remove button for the other half of that fix).
    CrmForm.embed_extracted_product_labels(
        values, fresh_product_labels, envelope, display_options
    )
    # A purely LOCAL draft (SaveDraft, never synced to CRM) can hold account/hco/
    # co-attendee ids outside the rep's embedded default options (e.g. picked via
    # search) with no CRM-hydrated label to fall back on either — without this,
    # reopening the draft renders those selections as raw Salesforce ids instead
    # of names. Resolve each uncovered id's name from the same CRM mapping table
    # that resolved it to a real id in the first place.
    CrmForm.embed_local_draft_labels(services.identity, values, envelope)
    # A saved key message can belong to a territory the CURRENT viewer isn't
    # assigned to (e.g. a realignment since the call was logged) — the live
    # options/key_messages fetch the FE uses to label the picklist is
    # territory-scoped (Groups_to_Share__c) and won't include it, so without
    # this an out-of-territory selection renders as a raw Salesforce id even
    # on an editable (non-read-only) draft. Embed the hydrated per-product
    # labels unconditionally — not gated on read_only, unlike the full bundle
    # below — so the FE can always fall back to them.
    saved_key_messages = display_options.get("product_messages")
    if saved_key_messages:
        envelope.setdefault("embedded_options", {})["product_messages"] = (
            saved_key_messages
        )
    # A view-only call: embed the saved display labels so the FE renders them with ZERO
    # option-fetches (address/hco/key-messages would otherwise show raw ids). The FE
    # skips its on-load option loads when read_only.
    if envelope.get("read_only") and display_options:
        envelope["embedded_options"] = display_options
    logger.info(
        "[crm.form] TOTAL duration=%.3fs tenant=%s session_id=%s rep=%s",
        time.perf_counter() - request_start,
        ctx.tenant,
        session_id,
        rep,
    )
    # Older session-history responses may omit this identity. Return the
    # authorized owner so follow-up option requests can use the same rep.
    envelope["provider_user_id"] = rep
    return envelope


@crm_v2_router.get("/{provider}/options/{field}")
async def get_options(
    provider: str,
    field: str,
    product_ids: list[str] = Query(default=[]),
    category_ids: list[str] = Query(default=[]),
    product_name: str | None = Query(default=None),
    discussion_type: str | None = Query(default=None),
    hcp_ids: list[str] = Query(default=[]),
    account_id: str | None = Query(default=None),
    hco: str | None = Query(default=None),
    q: str | None = Query(default=None),
    ctx: CallContext = Depends(get_call_context),
):
    """Dynamic dropdown options (backs the form's `options_source` fields).

    All sources resolve live — ``key_messages`` by ``product_ids`` (active detailing
    KMs per product), ``parent_hcos`` by ``hcp_ids``, ``hcp_addresses`` by
    ``account_id``, MSL's ``product_strategies`` (Category) by ``product_ids`` and
    optionally ``discussion_type`` (scopes to Proactive/Proactive MUN's "Company
    Initiative" categories vs. Reactive's disease-state ones), MSL's
    ``product_tactics`` by ``category_ids`` (cascades from Category), MSL's
    ``materials`` by ``product_name`` (the product's denormalized name, not its
    Id), all via a CRM read (or identity DB). ``product_strategies``/
    ``product_tactics`` fall back to a static offline list on any error (e.g. our
    integration user not yet granted read access to Product_Strategy_vod__c/
    Product_Plan_vod__c/Product_Tactic_vod__c — see reads.py). Searchable sources
    (``reps``) filter by ``q`` (type-ahead). Unknown/unwired sources → 400.
    """
    services = _services(provider, ctx.tenant)
    try:
        if field in GetCrmOptions._CRM_SOURCES:
            return await services.get_crm_options.execute(
                ctx.tenant,
                field,
                {
                    "hcp_ids": hcp_ids,
                    "product_ids": product_ids,
                    "category_ids": category_ids,
                    "product_name": product_name,
                    "discussion_type": discussion_type,
                    "account_id": account_id,
                    "hco": hco,
                    "provider_user_id": ctx.provider_user_id,
                    "q": q,
                    "persona": ctx.persona,
                },
            )
        raise ValueError(f"Unknown options field: {field!r}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@crm_v2_router.post("/{provider}/territory/validate")
async def validate_territory(
    provider: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_reference_call_context),
):
    """Which of the given HCPs are in the rep's territory."""
    services = _services(provider, ctx.tenant)
    return await services.validate_territory.validate_hcps(
        ctx.tenant, payload.get("hcp_ids", []), payload.get("territory", "")
    )


@crm_v2_router.post("/{provider}/hco/territory/validate")
async def validate_hco_territory(
    provider: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_reference_call_context),
):
    """Which of the given HCOs are in the rep's territory."""
    services = _services(provider, ctx.tenant)
    return await services.validate_hco_territory.validate_hcos(
        ctx.tenant, payload.get("hco_ids", []), payload.get("territory", "")
    )


@crm_v2_router.post("/{provider}/hco/lookup")
async def hco_lookup(
    provider: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_reference_call_context),
):
    """Parent HCOs for a set of HCPs."""
    services = _services(provider, ctx.tenant)
    return await services.hco_lookup.execute(ctx.tenant, payload.get("hcp_ids", []))


@crm_v2_router.get("/{provider}/entity/{entity_type}/{target}")
async def get_entity_value(
    provider: str,
    entity_type: str,
    target: str,
    ctx: CallContext = Depends(get_reference_call_context),
):
    """Site/address info for an HCP/HCO account id."""
    services = _services(provider, ctx.tenant)
    return await services.get_entity_value.execute(ctx.tenant, entity_type, target)


@crm_v2_router.get("/{provider}/calendar")
async def get_calendar(
    provider: str,
    start: str | None = Query(default=None),
    end: str | None = Query(default=None),
    ctx: CallContext = Depends(get_call_context),
):
    """The rep's CRM call-schedule calendar: every Call2 (all statuses) in the
    requested view range (``start``/``end`` = ``YYYY-MM-DD``) plus a ±7-day buffer,
    each event decorated with status colour, past/future, schedule-conflict, and a
    'created-in-Harness' star (see the tenant calendar styler). Empty on read error."""
    services = _services(provider, ctx.tenant)
    return await services.get_calendar.execute(
        ctx.tenant, ctx.provider_user_id, start, end
    )


@crm_v2_router.post("/{provider}/{session_id}")
async def submit(
    user: CurrentUser,
    provider: str,
    session_id: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_call_context),
):
    """Submit filled form values → CRM.

    The SDUI submit action's ``params`` (e.g. ``{"status": "Saved_vod"}`` for Save vs
    ``"Submitted_vod"`` for Save & Submit) are merged into the context so the tenant
    request mapper can set Call2 Status_vod__c. Tenant code sanitizes the status."""
    services = None
    # Action params (e.g. status) cannot override the authenticated identity.
    context = {
        **CrmForm.action_params(payload),
        "session_id": session_id,
        "rep": ctx.provider_user_id,
    }
    try:
        _ensure_not_locked(ctx.tenant, session_id)
        _ensure_admin_not_writing_in_prod(user)
        services = _services(provider, ctx.tenant)
        persona = await CrmForm.session_persona(ctx.tenant, session_id, ctx)
        context = {
            **CrmForm.action_params(payload),
            "session_id": session_id,
            "persona": persona,
            # OwnerId = the call's rep (session provider), not the drafter.
            "rep": await CrmForm.session_rep(session_id, ctx.provider_user_id),
            **CrmForm.edit_context(ctx.tenant, session_id),
        }
        _require_matching_rep(ctx, context["rep"])
        result = await services.submit_post_call.execute(
            ctx.tenant,
            persona,
            payload.get("values", {}),
            context,
        )
    except Exception as exc:
        await _notify_submit_failure(
            services,
            ctx.tenant,
            session_id,
            context,
            CrmForm.submit_action(context),
            exc,
        )
        raise
    return {
        "success": result.success,
        "duplicate": result.duplicate,
        "message": result.message,
        "created": result.created_count,
        "failed": result.failed_count,
        "external_call_id": result.external_call_id,
        "status": result.status,
        "record_url": result.record_url,
    }


@crm_v2_router.post("/{provider}/{session_id}/draft")
async def save_draft(
    provider: str,
    session_id: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_call_context),
):
    """Save the rep's current form values as a DRAFT — the "Save" action.

    Distinct from ``submit``/``submit_stream``: whether this touches the CRM at
    all is entirely up to the tenant's ``draft_mode()`` (see SaveDraft). For a
    "local" tenant (one client today), this never writes to Salesforce, so there's no
    duplicate-check/reconcile/CRM-write progress to stream — a single fast
    response, no SSE needed either way."""
    _ensure_not_locked(ctx.tenant, session_id)
    services = _services(provider, ctx.tenant)
    persona = await CrmForm.session_persona(ctx.tenant, session_id, ctx)
    context = {
        **CrmForm.action_params(payload),
        "session_id": session_id,
        "persona": persona,
        "rep": await CrmForm.session_rep(session_id, ctx.provider_user_id),
        **CrmForm.edit_context(ctx.tenant, session_id),
    }
    _require_matching_rep(ctx, context["rep"])
    result = await services.save_draft.execute(
        ctx.tenant,
        persona,
        payload.get("values", {}),
        context,
    )
    return {
        "success": result.success,
        "duplicate": result.duplicate,
        "message": result.message,
        "created": result.created_count,
        "failed": result.failed_count,
        "external_call_id": result.external_call_id,
        "status": result.status,
        "record_url": result.record_url,
    }


@crm_v2_router.post("/{provider}/{session_id}/stream")
async def submit_stream(
    user: CurrentUser,
    provider: str,
    session_id: str,
    payload: dict = Body(default_factory=dict),
    ctx: CallContext = Depends(get_call_context),
):
    """Submit → CRM, streaming every touchpoint as Server-Sent Events.

    Same inputs as the plain submit; the response is a ``text/event-stream`` where
    each event is one pipeline touchpoint (received → connect → validate → build →
    dedup → send → per-record → result → done)."""
    services = None
    # Action params (e.g. status) cannot override the authenticated identity.
    context = {
        **CrmForm.action_params(payload),
        "session_id": session_id,
        "rep": ctx.provider_user_id,
    }
    try:
        _ensure_not_locked(ctx.tenant, session_id)
        _ensure_admin_not_writing_in_prod(user)
        services = _services(provider, ctx.tenant)
        persona = await CrmForm.session_persona(ctx.tenant, session_id, ctx)
        context = {
            **CrmForm.action_params(payload),
            "session_id": session_id,
            "persona": persona,
            "rep": await CrmForm.session_rep(session_id, ctx.provider_user_id),
            **CrmForm.edit_context(ctx.tenant, session_id),
        }
        _require_matching_rep(ctx, context["rep"])
    except Exception as exc:
        # Fails before the stream opens (plain HTTP error) — still report it.
        await _notify_submit_failure(
            services,
            ctx.tenant,
            session_id,
            context,
            CrmForm.submit_action(context),
            exc,
        )
        raise
    emitter = SseEmitter()

    async def work(em: SseEmitter) -> None:
        try:
            await services.submit_post_call.execute(
                ctx.tenant, persona, payload.get("values", {}), context, emitter=em
            )
        except Exception as exc:
            # Observe only — re-raise so run_streamed emits its terminal error event
            # exactly as before.
            await _notify_submit_failure(
                services,
                ctx.tenant,
                session_id,
                context,
                CrmForm.submit_action(context),
                exc,
            )
            raise

    return StreamingResponse(
        run_streamed(emitter, work),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering so events flush live
        },
    )
