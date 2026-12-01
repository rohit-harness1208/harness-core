"""SubmitPostCall use-case — form values → request → composite → submit.

Orchestration only, via ports: resolve connection, map the request (tenant),
build the composite (tenant), **dedup-check**, submit, map the result. No CRM
field names or tenant `if`s here.

Copied from ``integrations/v2/application/submit_post_call.py``. Changes:
``soql`` comes from ``connectors.crm.crm`` (a recorded copy), ``reconcile``
and the notifier from this feature's copies.
"""

import json
import time
from dataclasses import replace
from typing import Any, Callable

from libs.commons.sse.emitter import NullEmitter, SseEmitter
from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm import reconcile, soql
from control_plane.features.call_logging.domain.dedup import collect_external_ids
from control_plane.features.call_logging.domain.models.call_log import (
    CrmCallStatus,
    from_crm_status,
)
from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.models.submit import SubmitResult
from control_plane.features.call_logging.domain.models.write_transport import (
    WriteTransport,
)
from control_plane.features.call_logging.domain.ports.crm_call_log import CrmCallLogPort
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort
from control_plane.features.call_logging.domain.ports.crm_provider import (
    CrmProviderPort,
)
from control_plane.features.call_logging.domain.ports.crm_writer import (
    CompositeWriterPort,
)
from control_plane.features.call_logging.services.crm_notifier import (
    CrmEvent,
    CrmNotifier,
    NullNotifier,
    Severity,
    safe_notify,
)

logger = get_logger(__name__)


def _anchor_reference_id(sub_reqs: list[dict]) -> str | None:
    """The reference id of the call that's the TRUE master/anchor of a
    submitted composite: ``call_parent`` if present (Group Detail / HCP-
    primary-with-location shapes — see composite/builder.py), else
    ``call_0`` (HCP-only / Call-only shapes, where the first attendee's call
    is the master). Other reference ids (``call_location``, ``call_1``,
    ``call_r0``, …) also start with "call" but are never the anchor."""
    refs = {s.get("referenceId") for s in sub_reqs if isinstance(s, dict)}
    if "call_parent" in refs:
        return "call_parent"
    if "call_0" in refs:
        return "call_0"
    return None


def _anchor_business_key(sub_reqs: list[dict]) -> str | None:
    """The reconcile business key (see reconcile.record_key) of the anchor
    call — needed because ``record_ids`` is keyed by business identity
    (usually the attendee's account id), not the literal reference id. A
    hardcoded ``"call:0"`` lookup only ever matched by coincidence: when
    ``record_ids`` came from a live CRM graph read it's keyed by attendee
    (e.g. ``call:001U000000Xv9AKIAZ``), so ``"call:0"`` silently resolved to
    a DIFFERENT attendee's call whenever one happened to exist under that
    exact literal key (from a stale, positionally-collapsed stored map —
    see write_envelope.py's ``_DROP_ON_UPDATE`` stripping ``Account_vod__c``
    on every update, which is what produces a "call:0"-shaped key at all)."""
    anchor_ref = _anchor_reference_id(sub_reqs)
    if not anchor_ref:
        return None
    sub = next(
        (
            s
            for s in sub_reqs
            if isinstance(s, dict) and s.get("referenceId") == anchor_ref
        ),
        None,
    )
    if not sub:
        return None
    return reconcile.record_key(anchor_ref, sub.get("body") or {})


def _first_call_id(summary: dict, anchor_ref: str | None) -> str | None:
    """The anchor call's CRM id from a CREATE response — matched by
    reference id (not the previous "reference id starts with 'call'"
    heuristic, which could pick a DIFFERENT attendee's call depending on the
    broker's response ordering — never guaranteed to match submission
    order).

    Deliberately returns None (not "the first record with an id at all")
    when the anchor's own entry isn't in the response — confirmed live: a
    PATCH of an already-existing call returns 204/no body, so the anchor
    never appears here with an id even though the write fully succeeded; if
    the SAME submit also freshly created a new child record (e.g. a rep
    adding one new Medical Discussion to an already-Planned call), an "any
    id" fallback here previously picked that CHILD's fresh id and reported
    it as the call's own external_call_id — a real, observed bug (a Medical_
    Discussion_vod__c id got stored as the session's call id, breaking every
    later reopen). The caller's own record_ids-based fallback (see
    SubmitPostCall._submit, right after this is called) already handles
    "the anchor already existed with a known id" correctly — from the
    business-keyed live graph read, never a guess — so this function has no
    business guessing here at all."""
    for entry in (summary or {}).get("succeeded", []) or []:
        entry = entry if isinstance(entry, dict) else {}
        if entry.get("referenceId") != anchor_ref:
            continue
        body = entry.get("body") if isinstance(entry.get("body"), dict) else {}
        return body.get("id")
    return None


def _summary_ok(raw: Any) -> bool:
    summary = (raw or {}).get("summary", {}) if isinstance(raw, dict) else {}
    return bool((summary or {}).get("all_succeeded", False))


def _http_status(raw: Any) -> Any:
    return raw.get("http_status") if isinstance(raw, dict) else None


def _is_timeout(raw: Any) -> bool:
    """The writer's own timeout result (composite_writer returns 504 +
    ``raw.error == "timeout"``) — the CRM may still have applied the write."""
    if not isinstance(raw, dict):
        return False
    broker = raw.get("raw")
    return _http_status(raw) == 504 or (
        isinstance(broker, dict) and broker.get("error") == "timeout"
    )


def _failure_reason(raw: Any) -> str | None:
    """A short reason for a failed write: the first failed record's CRM error
    message, else the broker's top-level message. Never the full payload."""
    if not isinstance(raw, dict):
        return None
    summary = raw.get("summary") if isinstance(raw.get("summary"), dict) else {}
    for entry in summary.get("failed") or []:
        body = entry.get("body") if isinstance(entry, dict) else None
        if isinstance(body, list) and body:
            first = body[0]
            msg = first.get("message") if isinstance(first, dict) else first
            if msg:
                return str(msg)
        elif body:
            return str(body)
    broker = raw.get("raw")
    if isinstance(broker, list) and broker and isinstance(broker[0], dict):
        broker = broker[0]
    if isinstance(broker, dict):
        for key in ("message", "errorMessage", "error_description", "error"):
            if broker.get(key):
                return str(broker[key])
    return None


class SubmitPostCall:
    def __init__(
        self,
        provider: CrmProviderPort,
        config: CrmConfigPort,
        client_factory: Callable[[ConnectionConfig], CrmClientPort],
        writer_factory: (
            Callable[[WriteTransport, CrmClientPort], CompositeWriterPort] | None
        ) = None,
        call_log: CrmCallLogPort | None = None,
        record_url_fn: Callable[[str, str | None], str | None] | None = None,
        notifier: CrmNotifier | None = None,
    ):
        self._provider = provider
        self._config = config
        self._client_factory = client_factory
        self._writer_factory = writer_factory
        self._call_log = call_log
        # (tenant, record_id) -> "View in CRM" deep-link (None if unconfigured).
        self._record_url_fn = record_url_fn
        # Outcome notifications (e.g. Slack). Never raises by contract; awaited
        # inline via safe_notify, bounded by its timeout. Default: drop silently.
        self._notifier = notifier or NullNotifier()

    async def execute(
        self,
        tenant: str,
        persona: str,
        form_values: dict,
        context: dict,
        emitter: SseEmitter | None = None,
    ) -> SubmitResult:
        em = emitter or NullEmitter()
        session_id = (context or {}).get("session_id")
        status = (context or {}).get("status")
        action = "Save & Submit" if status == "Submitted_vod" else "Save"
        await em.emit(
            "intake",
            "received",
            "ok",
            f"Got it — preparing your call for CRM ({action}).",
            {"session_id": session_id, "action": action, "status": status},
        )

        # ── connection ──
        await em.emit(
            "connect", "resolving_connection", "started", "Connecting to CRM…"
        )
        connection = self._config.get_connection(tenant)
        client = self._client_factory(connection)
        await em.emit("connect", "resolving_connection", "ok", "Connected to CRM.")

        # ── write transport + two-step decision ──
        # A submitted call can't be created+submitted in one ExternalWriter transaction ("you
        # may not update a submitted call or its supporting data"). So on Save & Submit
        # over the signal envelope we ALWAYS write Saved_vod first, then a second
        # parent-only write flips the status to Submitted_vod.
        get_transport = getattr(self._config, "get_write_transport", None)
        transport = get_transport(tenant) if get_transport else WriteTransport()
        submit_intent = status == "Submitted_vod"
        two_step = (
            submit_intent and (transport.envelope or "").strip().lower() == "signal"
        )
        existing_record_ids = (context or {}).get("existing_record_ids") or {}
        # Whether we CAN skip the save write and submit directly — only when the call is
        # already SAVED AND nothing new was added (every record already has an id);
        # confirmed once the composite is built (see below).
        can_direct = (
            two_step
            and bool(existing_record_ids)
            and (context or {}).get("existing_status") == "SAVED"
        )
        step_status = "Saved_vod" if two_step else status
        req_context = (
            {**(context or {}), "status": step_status} if two_step else context
        )

        # ── map + enrich ──
        request = self._provider.build_request(form_values, req_context)
        await em.emit(
            "prepare",
            "mapping_request",
            "ok",
            f"Prepared a {getattr(request, 'call_type', None) or 'call'} with "
            f"{len(getattr(request, 'hcps', ()) or ())} HCP(s) and "
            f"{len(getattr(request, 'discussed_products', ()) or ())} product(s).",
            {
                "call_type": getattr(request, "call_type", None),
                "hcps": len(getattr(request, "hcps", ()) or ()),
                "products": len(getattr(request, "discussed_products", ()) or ()),
            },
        )
        enrich = getattr(self._provider, "enrich_request", None)
        if enrich is not None:
            await em.emit(
                "enrich", "enriching", "started", "Fetching account details from CRM…"
            )
            request = await enrich(request, client, context)
            await em.emit("enrich", "enriching", "ok", "Account details ready.")
        # ── validate (authoritative, server-side) ──
        # This terminal "validated"/"failed" touchpoint is required by the
        # frontend's finalize() (CrmV2Form.tsx), which keys off step
        # "validated" to build the final SubmitResponse — without it the
        # submit ends with no result and a generic fallback message. The
        # duplicate-looking row this produces in the timeline (repeating the
        # failing check's own message) is a display concern, fixed in
        # CrmV2SubmitProgress.tsx by not rendering this specific terminal
        # marker as its own checklist row, rather than by dropping the event.
        blocking = await self._validate(request, client, context, em)
        if blocking is not None:
            await em.emit(
                "validate",
                "validated",
                "failed",
                f"Can't submit yet: {blocking['message']}",
                blocking.get("detail"),
            )
            await em.emit("done", "done", "failed", "")
            return SubmitResult(
                success=False, duplicate=False, message=blocking["message"]
            )
        await em.emit("validate", "validated", "ok", "All checks passed — proceeding.")

        # ── build composite ──
        await em.emit(
            "build", "building_composite", "started", "Assembling the call record…"
        )
        composite = self._provider.build_composite(
            request, persona, [], connection.api_version
        )
        # DEBUG, not INFO — this dump carries the rep's raw form composite,
        # HCP names and Medical Discussion question text included, so it must
        # never land in production logs at a level anyone scrapes by default
        # (Cursor Bugbot: "Submit logs full CRM payloads"). Still available
        # for local dev debugging by turning DEBUG on.
        logger.debug(
            "[submit_post_call] composite freshly built from the FORM (pre-reconcile, "
            "pre-write-envelope) for %s:\n%s",
            session_id,
            json.dumps(composite, indent=2, default=str),
        )
        sub_reqs = (
            (composite or {}).get("compositeRequest", [])
            if isinstance(composite, dict)
            else []
        )
        # Reconcile an edit against the LIVE CRM graph (matched by product / key-message)
        # so we update records in place — keeping each record's own immutable fields
        # (Type_vod__c) and reusing rep-created records instead of duplicating. Falls
        # back to the stored id-map if the read-back is unavailable.
        # "editing" = the session already has a logged CRM call. Keyed off existing_status
        # (set whenever a call row exists) as well as the id-map, so a direct-SF write —
        # whose stored record_ids may be empty — still counts as an edit and isn't blocked
        # by the duplicate gate.
        editing = bool(existing_record_ids) or bool(
            (context or {}).get("existing_status")
        )
        # A confirmed external_call_id (e.g. a rep-confirmed scheduled call linked
        # from outside Harness) lets the live graph read find it even though it never
        # carries our Medforce stamp.
        external_call_id = (context or {}).get("existing_external_call_id")
        # Live CRM reads that failed (fell back to stored ids) — surfaced as ONE
        # submit.edit_graph_read_failed warning, since a stale id-map can create
        # duplicate child records instead of updating them.
        edit_graph_errors: list[str] = []
        live_map = (
            await self._read_edit_graph(
                client,
                session_id,
                external_call_id,
                persona,
                failures=edit_graph_errors,
            )
            if editing
            else {}
        )
        record_ids = live_map or existing_record_ids  # live wins; stored as fallback
        # Direct submit only if EVERY record already exists — i.e. the rep added nothing
        # new. If anything is new, we must save first so the new records get created.
        composite_keys = {
            reconcile.record_key(s.get("referenceId"), s.get("body") or {})
            for s in sub_reqs
            if isinstance(s, dict)
        }
        direct_submit = bool(
            can_direct and composite_keys and composite_keys <= set(record_ids.keys())
        )
        await em.emit(
            "build",
            "composite_built",
            "ok",
            "Preparing the call for CRM.",
            {"count": len(sub_reqs)},
        )
        # ── dedup ──
        # Editing an existing call is an intentional update, not a duplicate — skip the
        # dedup gate and let the write update it.
        await em.emit(
            "dedup",
            "checking_duplicate",
            "started",
            "Checking whether this call was already logged…",
        )
        if not editing and await self._is_duplicate(client, composite):
            await em.emit(
                "dedup",
                "duplicate_check",
                "failed",
                "This call is already logged in CRM — nothing to submit.",
            )
            await em.emit("done", "done", "ok", "")
            return SubmitResult(
                success=False, duplicate=True, message="Already logged to CRM"
            )
        await em.emit(
            "dedup",
            "duplicate_check",
            "ok",
            "No existing record found — good to proceed.",
        )

        # ── write payload ──
        meta = self._write_meta(context, persona, connection.api_version)
        meta["tenant"] = tenant
        # For an edit, carry the live reconcile map so the tenant envelope stamps each
        # record's Id (matched by business key) and keeps its immutable CRM fields.
        meta["record_ids"] = record_ids if editing else None
        # Keep the transport identity (envelope/auth) in the event detail for
        # logs/debugging, but never name the broker (iConnect/ExternalWriter/Salesforce) in
        # the rep-facing message — it's just "CRM".
        await em.emit(
            "write",
            "resolving_transport",
            "ok",
            "Routing to CRM.",
            {"envelope": transport.envelope, "auth": transport.mechanism},
        )
        build_payload = getattr(self._provider, "build_write_payload", None)
        payload = (
            build_payload(composite, meta, transport.envelope)
            if build_payload
            else composite
        )
        await em.emit("write", "shaping_payload", "ok", "Packaging the call for CRM.")

        # Call-log entry (S3 bodies + latest-state row). Recorded per-write below;
        # best-effort — the adapter swallows its own errors so logging never blocks.
        # frontend_request is the raw {values, context} the FE sent us, as received —
        # logged verbatim for tracing, independent of composite/payload (OUR
        # transformed shapes sent onward to the CRM).
        frontend_request = {"values": form_values, "context": context}
        # Best-effort call-log steps that failed during this submit — coalesced
        # into at most ONE calllog.write_failed notification at the end.
        calllog_failures: list[str] = []
        log_entry = self._build_log_entry(
            composite,
            payload,
            meta,
            context,
            frontend_request=frontend_request,
            failures=calllog_failures,
        )

        writer = (
            self._writer_factory(transport, client) if self._writer_factory else None
        )
        flip_raw = None  # step-2 (submit flip) response, if a flip ran

        async def _write(p):
            return await (
                writer.submit(p, meta) if writer else client.submit_composite(p)
            )

        if direct_submit:
            # Already saved → skip the save write; go straight to the submit flip. The
            # payload still carries the existing Ids (stamped from record_ids), so the
            # flip can read the parent ids from it.
            await em.emit(
                "write",
                "sending_to_crm",
                "ok",
                "This call is already saved — submitting it.",
            )
            summary = {"all_succeeded": True, "succeeded": [], "failed": []}
            raw = {"summary": summary}
            all_ok = True
        else:
            save_msg = (
                "Saving your call to CRM…" if two_step else "Sending your call to CRM…"
            )
            await em.emit("write", "sending_to_crm", "started", save_msg)
            if self._call_log is not None and log_entry is not None:
                if await self._call_log.record_request(log_entry) is False:
                    calllog_failures.append("record_request")
            raw = await _write(payload)
            if self._call_log is not None and log_entry is not None:
                if (
                    await self._call_log.record_result(
                        log_entry, raw if isinstance(raw, dict) else {}, client=client
                    )
                    is False
                ):
                    calllog_failures.append("record_result")
            summary = (raw or {}).get("summary", {}) if isinstance(raw, dict) else {}
            broker_raw = (raw or {}).get("raw") if isinstance(raw, dict) else None
            http_status = (
                (raw or {}).get("http_status") if isinstance(raw, dict) else None
            )
            all_ok = summary.get("all_succeeded", False)
            # On failure, carry the FULL broker response (+ status) into the event detail
            # so the UI's "Show technical details" reveals exactly what CRM returned.
            await em.emit(
                "write",
                "crm_response",
                "ok" if all_ok else "failed",
                (
                    "Saved to CRM."
                    if (all_ok and two_step)
                    else (
                        "CRM accepted the request."
                        if all_ok
                        else "CRM reported failures."
                    )
                ),
                (
                    None
                    if all_ok
                    else {"http_status": http_status, "response": broker_raw}
                ),
            )
            await self._emit_records(em, summary)

        # The save result (counts + external_call_id come from THIS write, even in the
        # two-step flow — the flip re-sends the same graph and returns no new records).
        result = self._to_result(raw, sub_reqs, "Saved_vod" if two_step else status)
        # _to_result only finds external_call_id via a CREATE's response body ("id").
        # An edit of an already-scheduled/saved call (e.g. submitting a Planned call
        # straight to Submitted) writes PATCH updates for every record — Salesforce's
        # composite response for a successful PATCH is 204 with an empty body, so
        # there's no "id" anywhere in the summary even though the write fully
        # succeeded. The call's real id was already known going in (via record_ids,
        # from the live edit-graph read above) — fall back to that so a pure-update
        # submit still reports its external_call_id (and the "View in CRM" link).
        if all_ok and not result.external_call_id:
            anchor = (record_ids.get(_anchor_business_key(sub_reqs)) or {}).get("id")
            if anchor:
                result = replace(result, external_call_id=anchor)

        # ── step 2: re-send the FULL saved graph with status → Submitted_vod ──
        if two_step and all_ok:
            # Every record's id: already-known ids for a direct submit, else the ids the
            # save write just produced (created) / carried (updated). The flip stamps
            # them so the full graph lands as an UPDATE, not a create.
            # For the flip re-send: direct submit already has the live map; a save-then
            # -submit re-reads the graph (now incl. the just-created records) so the flip
            # updates every record in place (keeping immutable fields).
            #
            # The read MUST use the anchor id the save write just produced
            # (result.external_call_id), not the original (often None, for a
            # brand-new call) ``external_call_id`` captured from context before
            # the save ever ran. Confirmed live: the save's own
            # CLIENTA_IO_Link_External_ID__c stamp does not reliably survive on
            # Salesforce's side for every call shape, so a read keyed only on
            # that stamp (no known Id to fall back to) can come back empty —
            # falling through to build_record_ids, whose keys are computed from
            # THIS SAME resend's own composite and should agree with its own
            # covered_keys, but in practice still lost track of an attendee the
            # save write had just created a moment earlier (a real, observed
            # bug: a freshly-created HCP attendee got queued for DELETE on the
            # very next line of the SAME submit, with mismatched field values,
            # because the flip's own reconcile map didn't carry her). Passing
            # the now-known anchor id lets the read match by literal Id (see
            # existing_call_graph_soql's "OR Id = eid" clause) regardless of
            # whether the stamp persisted — confirmed live this reliably finds
            # every record the save write just created.
            anchor_id_for_read = external_call_id or result.external_call_id
            full_ids = (
                dict(record_ids)
                if direct_submit
                else (
                    await self._read_edit_graph(
                        client,
                        session_id,
                        anchor_id_for_read,
                        persona,
                        failures=edit_graph_errors,
                    )
                    or reconcile.build_record_ids(payload, summary)
                )
            )
            flip_raw = await self._submit_step(
                em,
                writer,
                client,
                composite,
                full_ids,
                meta,
                transport.envelope,
                connection.api_version,
            )
            # For a direct submit the anchor id comes from the known parent.
            if direct_submit and not result.external_call_id:
                parent = full_ids.get(_anchor_business_key(sub_reqs)) or {}
                result = replace(result, external_call_id=parent.get("id"))
            flip_summary = (
                (flip_raw or {}).get("summary", {})
                if isinstance(flip_raw, dict)
                else {}
            )
            if flip_summary.get("all_succeeded", False):
                if self._call_log is not None and log_entry is not None:
                    if await self._call_log.record_submitted(log_entry) is False:
                        calllog_failures.append("record_submitted")
                result = replace(
                    result, status=CrmCallStatus.SUBMITTED, message="Submitted to CRM"
                )
            else:
                # The call IS saved; only the submit flip failed → let the rep retry it.
                result = replace(
                    result,
                    success=False,
                    message="Saved to CRM, but the submit step failed — please try submitting again.",
                )
        # Attach the "View in CRM" deep-link for the saved/submitted call.
        if result.external_call_id and self._record_url_fn is not None:
            try:
                link = self._record_url_fn(tenant, result.external_call_id)
            except Exception as e:
                logger.warning("[submit_post_call] record link build failed: %s", e)
                link = None
            if link:
                result = replace(result, record_url=link)
        if result.success and result.status == CrmCallStatus.SUBMITTED:
            # Tenant-owned, optional hook (default no-op) — e.g. ClientA triggers
            # feature extraction here, since CRM v2 has no v1 "Agree and Submit"
            # conversation-summary step. See provider_adapter.py::on_submitted.
            hook = getattr(self._provider, "on_submitted", None)
            if hook is not None:
                await hook(session_id, tenant, request, client)
        await self._emit_result(em, result, action)
        await em.emit("done", "done", "ok", "All done.")
        # Notifications go out after the rep's SSE result/done, so Slack latency
        # (bounded by the notifier timeout) never delays what the rep sees.
        # At most one terminal outcome event + one coalesced call-log event.
        try:
            events = self._notification_events(
                tenant,
                session_id,
                context,
                action,
                request,
                result,
                raw,
                flip_raw,
                two_step and all_ok,
                calllog_failures,
                edit_graph_errors,
            )
        except Exception as e:  # building an event must never break a submit
            logger.error("[submit_post_call] notification build failed: %r", e)
            events = []
        for event in events:
            await safe_notify(self._notifier, event)
        return result

    @classmethod
    def _notification_events(
        cls,
        tenant: str,
        session_id: str | None,
        context: dict,
        action: str,
        request: Any,
        result: SubmitResult,
        save_raw: Any,
        flip_raw: Any,
        flip_ran: bool,
        calllog_failures: list[str],
        edit_graph_errors: list[str] | None = None,
    ) -> list[CrmEvent]:
        base = {
            "tenant": tenant,
            "session_id": session_id,
            "actor": (context or {}).get("rep"),
        }
        events = []
        outcome = cls._outcome_event(
            base, action, request, result, save_raw, flip_raw, flip_ran
        )
        if outcome is not None:
            events.append(outcome)
        if calllog_failures:
            events.append(
                CrmEvent(
                    kind="calllog.write_failed",
                    severity=Severity.WARN,
                    title="Post-Call CRM Call Log Write Failed",
                    facts={
                        "Action": action,
                        "Failed Steps": ", ".join(calllog_failures),
                        "CRM Call ID": result.external_call_id or "N/A",
                    },
                    **base,
                )
            )
        if edit_graph_errors:
            events.append(
                CrmEvent(
                    kind="submit.edit_graph_read_failed",
                    severity=Severity.WARN,
                    title="Post-Call CRM Edit Read Failed (used stored record ids)",
                    facts={
                        "Action": action,
                        "Failed Reads": str(len(edit_graph_errors)),
                        "CRM Call ID": result.external_call_id or "N/A",
                    },
                    error=edit_graph_errors[0],
                    **base,
                )
            )
        return events

    @staticmethod
    def _outcome_event(
        base: dict,
        action: str,
        request: Any,
        result: SubmitResult,
        save_raw: Any,
        flip_raw: Any,
        flip_ran: bool,
    ) -> CrmEvent | None:
        """The single terminal notification for a completed submit, or None (a
        plain successful Save is not notified). Exactly one leg decides it: the
        save/single write if it failed, else the submit flip if it ran and
        failed, else success-when-SUBMITTED."""
        facts = {
            "Action": action,
            "CRM Call ID": result.external_call_id or "N/A",
            "HCPs": str(len(getattr(request, "hcps", ()) or ())),
            "Records Created": str(result.created_count),
            "Records Failed": str(result.failed_count),
        }
        save_ok = _summary_ok(save_raw)
        if not save_ok or (flip_ran and not _summary_ok(flip_raw)):
            leg, step = (save_raw, "save") if not save_ok else (flip_raw, "submit")
            facts["HTTP Status"] = str(_http_status(leg) or "N/A")
            facts["Step"] = step
            error = _failure_reason(leg) or result.message
            if _is_timeout(leg):
                kind, title = "submit.timeout", "Post-Call CRM Submit Timed Out"
            elif step == "save":
                kind, title = "submit.crm_rejected", "Post-Call CRM Submit Rejected"
            else:
                kind, title = (
                    "submit.flip_failed",
                    "Post-Call CRM Submit Failed (call saved, submit step failed)",
                )
            return CrmEvent(
                kind=kind,
                severity=Severity.ERROR,
                title=title,
                facts=facts,
                error=error,
                **base,
            )
        if result.success and result.status == CrmCallStatus.SUBMITTED:
            facts["HTTP Status"] = str(_http_status(flip_raw or save_raw) or "N/A")
            return CrmEvent(
                kind="submit.succeeded",
                severity=Severity.INFO,
                title="Post-Call CRM Submit Successful",
                facts=facts,
                **base,
            )
        return None

    async def _read_edit_graph(
        self,
        client,
        session_id: str,
        external_call_id: str | None = None,
        persona: str | None = None,
        failures: list[str] | None = None,
    ) -> dict:
        """Read the live CRM call graph for an edit → business-key reconcile map (ids +
        immutable fields to keep). Best-effort: empty on any failure so the caller falls
        back to the stored id-map; the failure is appended to ``failures``. ``persona``
        is passed straight through to ``parse_graph_reconcile`` (see its own docstring)
        — a call this app has never successfully written before has no CRM-side signal
        of its own to key off."""
        soql_fn = getattr(self._provider, "edit_graph_soql", None)
        query = soql_fn(session_id, external_call_id) if soql_fn else None
        if not query:
            return {}
        try:
            records = await client.query(query)
            # DEBUG, not INFO — the live CRM graph read carries HCP names and
            # Medical Discussion question text (Cursor Bugbot: "Submit logs
            # full CRM payloads"). Same reasoning as the composite dump above.
            logger.debug(
                "[submit_post_call] LIVE CRM graph read for %s (external_call_id=%s):\n%s",
                session_id,
                external_call_id,
                json.dumps(records, indent=2, default=str),
            )
            graph = reconcile.parse_graph_reconcile(records, persona=persona) or {}
            logger.debug(
                "[submit_post_call] reconcile map (id + keep + fields per business key) "
                "for %s:\n%s",
                session_id,
                json.dumps(graph, indent=2, default=str),
            )
            return graph
        except Exception as exc:
            logger.warning(
                "[submit_post_call] edit-graph read failed for %s: %s", session_id, exc
            )
            if failures is not None:
                failures.append(str(exc) or type(exc).__name__)
            return {}

    async def _submit_step(
        self, em, writer, client, composite, full_ids, meta, envelope, api_version
    ):
        """Step 2 of Save & Submit: re-send the SAME full call graph with each Call2's
        status flipped to Submitted_vod, every record Id-stamped (from ``full_ids``) so
        it lands as an update. ExternalWriter re-validates the whole record on every write, so a
        stripped {Id, Status} body is rejected — the full body is required."""
        build_flip = getattr(self._provider, "build_submit_flip", None)
        flip = build_flip(composite, api_version) if build_flip else None
        if not (
            flip
            and full_ids
            and (flip.get("compositeRequest") if isinstance(flip, dict) else False)
        ):
            await em.emit(
                "write",
                "submitting",
                "failed",
                "Couldn't submit the saved call (no record to submit).",
            )
            return {"summary": {"all_succeeded": False, "succeeded": [], "failed": [1]}}
        await em.emit(
            "write", "submitting", "started", "Submitting the saved call to CRM…"
        )
        build_payload = getattr(self._provider, "build_write_payload", None)
        # The flip is a status change, not a content edit — it must not add, update, or
        # delete children. build_submit_flip may drop object types that can't be touched
        # once the call submits (e.g. ClientA's Medical_Discussion_vod__c — ExternalWriter
        # forbids both updating AND deleting a submitted Medical Discussion). Restrict the
        # Id-map to the types that survived into the flip, so a dropped record is left
        # entirely alone: not re-stamped as an update, and — crucially — not diffed as a
        # "removed" record and sent as a DELETE. Types still present (OS/FRM's own
        # detail/key-message/discussion children) keep the full Id-map, unchanged.
        flip_types = {
            (sub.get("url") or "").rstrip("/").rsplit("/", 1)[-1]
            for sub in (flip.get("compositeRequest") or [])
        }
        flip_ids = {
            k: v
            for k, v in (full_ids or {}).items()
            if (v or {}).get("type") in flip_types
        }
        flip_meta = {**meta, "record_ids": flip_ids}  # stamp survivors' Ids → update
        flip_payload = (
            build_payload(flip, flip_meta, envelope) if build_payload else flip
        )
        raw = await (
            writer.submit(flip_payload, flip_meta)
            if writer
            else client.submit_composite(flip_payload)
        )
        summary = (raw or {}).get("summary", {}) if isinstance(raw, dict) else {}
        ok = summary.get("all_succeeded", False)
        await em.emit(
            "write",
            "submitted",
            "ok" if ok else "failed",
            "Call submitted to CRM." if ok else "The submit step failed.",
            (
                None
                if ok
                else {
                    "http_status": (raw or {}).get("http_status"),
                    "response": (raw or {}).get("raw"),
                }
            ),
        )
        return raw

    def _build_log_entry(
        self,
        composite: dict,
        payload: dict,
        meta: dict,
        context: dict,
        frontend_request: dict | None = None,
        failures: list[str] | None = None,
    ):
        """Tenant maps composite/payload → a CallLogEntry. Defensive: a mapper error
        must never break the submit — returns None so logging is simply skipped (and
        reported via ``failures``, since the whole call log is lost)."""
        build = getattr(self._provider, "build_call_log_entry", None)
        if build is None:
            return None
        try:
            return build(
                composite, payload, meta, context, frontend_request=frontend_request
            )
        except Exception as e:
            logger.warning("[submit_post_call] build_call_log_entry failed: %s", e)
            if failures is not None:
                failures.append("build_call_log_entry")
            return None

    async def _validate(self, request, client, context, em) -> dict | None:
        """Run the tenant's validation checks, stream each, return the first blocking
        failure (or None if all pass / no validator)."""
        validate = getattr(self._provider, "validate_request", None)
        if validate is None:
            return None
        await em.emit("validate", "validating", "started", "Running checks…")
        checks = await validate(request, client, context) or []
        first_block = None
        for c in checks:
            await em.emit(
                "validate",
                f"validate.{c['check']}",
                c["status"],
                c["message"],
                c.get("detail"),
            )
            if c["status"] == "failed" and c.get("blocking") and first_block is None:
                first_block = c
        return first_block

    _RECORD_LABEL = {
        "call": "Call",
        "detail": "Product detail",
        "km": "Key message",
        "disc": "Discussion note",
    }

    async def _emit_records(self, em, summary: dict) -> None:
        """One touchpoint per composite sub-response (created / failed)."""
        for entry in summary.get("succeeded", []) or []:
            entry = entry if isinstance(entry, dict) else {}
            kind, label = self._record_label(entry.get("referenceId"))
            rid = (
                (entry.get("body") or {}).get("id")
                if isinstance(entry.get("body"), dict)
                else None
            )
            await em.emit(
                "records",
                f"record.{kind}",
                "ok",
                f"{label} logged.",
                {"id": rid, "referenceId": entry.get("referenceId")},
            )
        for entry in summary.get("failed", []) or []:
            entry = entry if isinstance(entry, dict) else {}
            kind, label = self._record_label(entry.get("referenceId"))
            body = entry.get("body")
            err = (
                body[0].get("message") if isinstance(body, list) and body else str(body)
            )
            await em.emit(
                "records",
                f"record.{kind}",
                "failed",
                f"{label} failed: {err}",
                {"referenceId": entry.get("referenceId"), "error": err},
            )

    def _record_label(self, reference_id: str | None) -> tuple[str, str]:
        prefix = (reference_id or "").split("_", 1)[0]
        return prefix or "record", self._RECORD_LABEL.get(prefix, "Record")

    @staticmethod
    async def _emit_result(em, result: SubmitResult, action: str) -> None:
        if result.success:
            verb = (
                "Submitted to CRM"
                if action.startswith("Save &")
                else "Saved to CRM as a draft"
            )
            await em.emit(
                "result",
                "result",
                "ok",
                f"{verb}.",
                {
                    "created": result.created_count,
                    "failed": result.failed_count,
                    "external_call_id": result.external_call_id,
                    "status": result.status,
                    "record_url": result.record_url,
                },
            )
        elif result.created_count:
            await em.emit(
                "result",
                "result",
                "failed",
                "Some of this call didn't reach CRM. Please try submitting again.",
                {"created": result.created_count, "failed": result.failed_count},
            )
        else:
            await em.emit(
                "result",
                "result",
                "failed",
                f"Couldn't log to CRM: {result.message}",
                {"message": result.message},
            )

    @staticmethod
    def _write_meta(context: dict, persona: str, api_version: str) -> dict:
        """Call context an envelope may need (the signal envelope needs the header
        block; the composite envelope ignores it). ``call_type`` here is the
        session-level planned/unplanned, distinct from the Crm Call_Type_vod__c."""
        ctx = context or {}
        now = int(time.time())
        return {
            "session_id": ctx.get("session_id"),
            "user_id": ctx.get("rep") or ctx.get("provider_user_id"),
            "persona": persona,
            "call_type": ctx.get("call_type") or "unplanned",
            "created_at": ctx.get("created_at") or now,
            "updated_at": ctx.get("updated_at") or now,
            "api_version": api_version,
        }

    async def _is_duplicate(self, client: CrmClientPort, composite: dict) -> bool:
        found = collect_external_ids(composite, self._provider.dedup_specs())
        for (sobject, field), ids in found.items():
            query = soql.select_where_in(sobject, ["Id"], field, ids)
            if await client.query(query):
                return True
        return False

    @staticmethod
    def _to_result(
        raw: Any, sub_reqs: list[dict], status: str | None = None
    ) -> SubmitResult:
        summary = (raw or {}).get("summary", {}) if isinstance(raw, dict) else {}
        succeeded = summary.get("all_succeeded", False)
        # Report OUR lifecycle status: success → SAVED/SUBMITTED (from the intended
        # CRM status), failure → FAILED. Never echo the intended status on a failure.
        outcome = (
            (from_crm_status(status) or CrmCallStatus.SAVED)
            if succeeded
            else CrmCallStatus.FAILED
        )
        return SubmitResult(
            success=bool(succeeded),
            created_count=len(summary.get("succeeded", [])),
            failed_count=len(summary.get("failed", [])),
            message="Logged to CRM" if succeeded else "Submission had failures",
            raw=raw if isinstance(raw, dict) else None,
            external_call_id=(
                _first_call_id(summary, _anchor_reference_id(sub_reqs))
                if succeeded
                else None
            ),
            status=outcome,
        )
