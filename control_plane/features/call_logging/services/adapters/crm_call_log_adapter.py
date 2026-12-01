"""CrmCallLogAdapter — CrmCallLogPort over the v2 S3 logger + repository.

Best-effort by contract: every public method swallows its own errors (logged) so a
logging failure never propagates into the submit flow. S3 and DB are independent —
a failed S3 put still lets the DB row upsert (with whatever keys we got).

Sync work (boto3 + SyncSessionLocal) runs in a worker thread so the event loop
isn't blocked.

Copied from ``integrations/v2/adapters/persistence/crm_call_log_adapter.py``.
Changes: imports point at this feature's copies (and connectors' recorded
copies); nothing else changed.
"""

import asyncio
import re
from datetime import datetime, timezone
from typing import Any, Callable

from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm import reconcile
from control_plane.features.call_logging.domain.models.call_log import (
    CallLogEntry,
    CrmCallStatus,
    from_crm_status,
)
from control_plane.features.call_logging.domain.ports.crm_call_log import CrmCallLogPort
from control_plane.features.call_logging.services.adapters.crm_call_s3_logger import (
    CrmCallS3Logger,
)

logger = get_logger(__name__)

# S3 folder segment (matches the v1 layout so both eras share one bucket structure).
_S3_PROVIDER_SEGMENT = "crm_crm"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _anchor_reference_id(sub_reqs: list[dict]) -> str | None:
    """The reference id of the call that's the TRUE master/anchor of a
    submitted composite: ``call_parent`` if present (Group Detail / HCP-
    primary-with-location shapes — see composite/builder.py), else
    ``call_0`` (HCP-only / Call-only shapes, where the first attendee's call
    is the master). Other reference ids (``call_location``, ``call_1``,
    ``call_r0``, …) also start with "call" but are never the anchor. Mirrors
    submit_post_call.py's ``_anchor_reference_id`` — see that module for the
    original fix this ports."""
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
    hardcoded ``"call:0"`` lookup only ever matches by coincidence."""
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
    """The anchor call's CRM id from a CREATE response — matched by reference
    id, never "any succeeded record with an id at all". Deliberately returns
    None when the anchor's own entry isn't in the response (e.g. a PATCH of an
    already-existing call returns no body) rather than falling back to the
    first id found: a real, observed bug (fixed in submit_post_call.py, not
    ported here until now) was a freshly-created CHILD record's id — from the
    SAME write, when it also created one new child alongside a pure update of
    the call — getting picked up here and stored as the session's own
    external_call_id, permanently poisoning every later hydrate/reconcile for
    that session (they'd query the CRM for a Call2_vod__c row using a
    Medical_Discussion_vod__c id, always get zero rows back, and the review
    screen would render every field blank even though the actual call record
    was fine)."""
    if not anchor_ref:
        return None
    for entry in (summary or {}).get("succeeded") or []:
        entry = entry if isinstance(entry, dict) else {}
        if entry.get("referenceId") != anchor_ref:
            continue
        body = entry.get("body") if isinstance(entry.get("body"), dict) else {}
        return body.get("id")
    return None


def _anchor_call_id(
    record_ids: dict, summary: dict, sub_reqs: list[dict]
) -> str | None:
    """The session's canonical Call id = the anchor call (business-keyed —
    see _anchor_business_key), falling back to that same anchor's CREATE
    response id if it isn't already known. Preferring the known id keeps
    external_call_id stable across edits (child sub-calls come and go)."""
    business_key = _anchor_business_key(sub_reqs)
    known = (record_ids.get(business_key) or {}).get("id") if business_key else None
    return known or _first_call_id(summary, _anchor_reference_id(sub_reqs))


def _first_error(summary: dict) -> str | None:
    for entry in (summary or {}).get("failed") or []:
        body = (entry or {}).get("body")
        if isinstance(body, list) and body:
            return body[0].get("message") if isinstance(body[0], dict) else str(body)
        if body:
            return str(body)
    return None


# .../services/data/v63.0/sobjects/Call2_vod__c/a04WF000008OUy1YAG → (Call2_vod__c, a04WF...)
_LOCATION_RE = re.compile(r"/sobjects/([^/]+)/([^/]+)/?$")


def _parse_location(location: str) -> tuple[str, str] | None:
    """A succeeded sub-request's ``httpHeaders.Location`` → (object_type, id), or
    None if it doesn't look like a Salesforce record URL."""
    match = _LOCATION_RE.search(location or "")
    return (match.group(1), match.group(2)) if match else None


async def _enrich_with_live_records(summary: dict, client: Any) -> None:
    """Fetch each succeeded record's OWN live field values (via its ``Location``)
    and stash them on the entry as ``record`` — so what gets logged to S3 is the
    record as actually persisted in the CRM, not just the write acknowledgement
    (``{id, success, errors}``). Mutates ``summary`` in place. Best-effort per
    record: a client with no ``get_record`` support, or any single fetch failing,
    never blocks the others or the surrounding submit/log flow."""
    if client is None:
        return
    succeeded = [
        e for e in (summary or {}).get("succeeded") or [] if isinstance(e, dict)
    ]

    async def _fetch(entry: dict) -> None:
        location = ((entry.get("httpHeaders") or {}).get("Location")) or ""
        parsed = _parse_location(location)
        if not parsed:
            return
        object_type, record_id = parsed
        try:
            entry["record"] = await client.get_record(object_type, record_id)
        except Exception as e:
            logger.debug(
                "[crm_call_log] live record fetch failed for %s %s: %s",
                object_type,
                record_id,
                e,
            )

    if succeeded:
        await asyncio.gather(*(_fetch(e) for e in succeeded))


class CrmCallLogAdapter(CrmCallLogPort):
    def __init__(
        self,
        repo=None,
        logger_factory: Callable[[str], CrmCallS3Logger] | None = None,
    ):
        if repo is None:
            from control_plane.features.call_logging.services.stores import (
                crm_call_records as repo,
            )
        self._repo = repo
        self._logger_factory = logger_factory or (
            lambda session_id: CrmCallS3Logger(session_id, _S3_PROVIDER_SEGMENT)
        )

    async def record_request(self, entry: CallLogEntry) -> bool:
        try:
            return await asyncio.to_thread(self._record_request_sync, entry)
        except Exception as e:  # never block the submit
            logger.warning("[crm_call_log] record_request failed (non-blocking): %s", e)
            return False

    async def record_result(
        self, entry: CallLogEntry, write_result: dict, client: Any = None
    ) -> bool:
        write_result = write_result or {}
        ok = True
        try:
            # Async (needs the CRM client) — done here, before handing off to the
            # worker thread, which only has plain dicts (no client/event loop).
            await _enrich_with_live_records(write_result.get("summary") or {}, client)
        except Exception as e:
            ok = False
            logger.warning(
                "[crm_call_log] live record fetch failed (non-blocking): %s", e
            )
        try:
            if not await asyncio.to_thread(
                self._record_result_sync, entry, write_result
            ):
                ok = False
        except Exception as e:
            ok = False
            logger.warning("[crm_call_log] record_result failed (non-blocking): %s", e)
        return ok

    async def upsert_inbound(self, entry: CallLogEntry) -> None:
        try:
            await asyncio.to_thread(self._upsert_inbound_sync, entry)
        except Exception as e:
            logger.warning("[crm_call_log] upsert_inbound failed (non-blocking): %s", e)

    async def record_submitted(self, entry: CallLogEntry) -> bool:
        try:
            await asyncio.to_thread(self._record_submitted_sync, entry)
        except Exception as e:
            logger.warning(
                "[crm_call_log] record_submitted failed (non-blocking): %s", e
            )
            return False
        return True

    async def link_started_call(self, entry: CallLogEntry) -> None:
        try:
            await asyncio.to_thread(self._link_started_call_sync, entry)
        except Exception as e:
            logger.warning(
                "[crm_call_log] link_started_call failed (non-blocking): %s", e
            )

    # ── sync bodies (run in a worker thread) ──────────────────────────────────

    def _record_request_sync(self, entry: CallLogEntry) -> bool:
        """Returns False when the S3 request log failed (the row is still upserted)."""
        s3 = self._logger_factory(entry.session_id or "unknown")
        composite_key = payload_key = frontend_request_key = None
        s3_ok = True
        try:
            composite_key, payload_key, frontend_request_key = s3.log_request(
                entry.composite, entry.payload, entry.frontend_request
            )
        except Exception as e:
            s3_ok = False
            logger.warning("[crm_call_log] S3 request log failed: %s", e)
        # stash keys for the result phase's metadata.json attempt entry
        entry._s3 = {  # type: ignore[attr-defined]
            "composite_key": composite_key,
            "payload_key": payload_key,
            "frontend_request_key": frontend_request_key,
            "bucket": s3.bucket,
        }
        meta = dict(entry.crm_metadata or {})
        if composite_key:
            meta["composite_s3_key"] = composite_key
        if payload_key:
            meta["payload_s3_key"] = payload_key
        if frontend_request_key:
            meta["frontend_request_s3_key"] = frontend_request_key
        # Keep the CRM's own status for reference; our status column is our lifecycle
        # enum — PROCESSING until the write returns an outcome.
        if entry.status:
            meta["crm_status"] = entry.status
        self._repo.upsert_outbound(
            entry.tenant,
            entry.provider,
            entry.session_id,
            {
                "provider_user_id": entry.provider_user_id,
                "status": CrmCallStatus.PROCESSING,
                "call_datetime": entry.call_datetime,
                "s3_bucket": s3.bucket,
                "request_s3_key": payload_key or composite_key,
                "crm_metadata": meta,
            },
        )
        return s3_ok

    def _record_result_sync(self, entry: CallLogEntry, write_result: dict) -> bool:
        """Returns False when the S3 result log failed (the row is still upserted)."""
        s3 = self._logger_factory(entry.session_id or "unknown")
        s3_ok = True
        summary = write_result.get("summary") or {}
        http_status = write_result.get("http_status")
        checksum = write_result.get("checksum")
        all_ok = bool(summary.get("all_succeeded"))
        # Only refresh the id-map / anchor on a SUCCESSFUL write. A rolled-back write
        # (allOrNone) created nothing — leave the prior map untouched (None → the repo's
        # COALESCE/|| merge preserves it) so we don't lose known ids on a failure.
        record_ids = (
            reconcile.build_record_ids(entry.payload, summary) if all_ok else {}
        )
        # sub_reqs comes from entry.payload — the SAME source build_record_ids
        # just used above — not entry.composite (the raw pre-write-envelope form
        # composite, used only for S3 logging in this adapter). write_envelope's
        # per-update field stripping (e.g. dropping Account_vod__c) happens
        # between composite and payload, and reconcile.record_key's business key
        # depends on exactly which fields are present in the body it's given —
        # computing the anchor's key from a different body than record_ids was
        # built from would silently mismatch (record_ids.get(business_key)
        # always missing, falling through to the CREATE-response fallback).
        payload = entry.payload if isinstance(entry.payload, dict) else {}
        sub_reqs = payload.get("call_objects") or payload.get("compositeRequest") or []
        external_call_id = (
            _anchor_call_id(record_ids, summary, sub_reqs) if all_ok else None
        )

        response_key = detailed_key = None
        try:
            response_key = s3.log_response(
                write_result.get("raw") or write_result.get("response")
            )
            # A folder, not a single file — log_detailed_records writes one JSON per
            # record (named by its own Salesforce id) under this prefix.
            detailed_key = s3.log_detailed_records(summary)
            stashed = getattr(entry, "_s3", {}) or {}
            s3.update_metadata(
                {
                    "timestamp": _now_iso(),
                    "composite_key": stashed.get("composite_key"),
                    "payload_key": stashed.get("payload_key"),
                    "response_key": response_key,
                    "detailed_key": detailed_key,
                    "status": "success" if all_ok else "failed",
                    "http_status": http_status,
                    "checksum": checksum,
                    "error_message": None if all_ok else _first_error(summary),
                }
            )
        except Exception as e:
            s3_ok = False
            logger.warning("[crm_call_log] S3 result log failed: %s", e)

        import json as _json

        meta = {
            "checksum": checksum,
            "http_status": str(http_status) if http_status is not None else None,
            "response_s3_key": response_key,
            "detailed_s3_key": detailed_key,
            "submit_succeeded": str(all_ok).lower(),
            # serialized {referenceId: {id, type}} — used by the reconcile edit path
            "record_ids": _json.dumps(record_ids) if record_ids else None,
        }
        meta = {k: v for k, v in meta.items() if v is not None}
        # Row status reflects the OUTCOME: success → SAVED/SUBMITTED (from the
        # intended CRM action), failure → FAILED (never leave it as "submitted").
        row_status = (
            (from_crm_status(entry.status) or CrmCallStatus.SAVED)
            if all_ok
            else CrmCallStatus.FAILED
        )
        self._repo.upsert_outbound(
            entry.tenant,
            entry.provider,
            entry.session_id,
            {
                "external_call_id": external_call_id,
                "status": row_status,
                "response_s3_key": response_key,
                "crm_metadata": meta,
            },
        )
        return s3_ok

    def _record_submitted_sync(self, entry: CallLogEntry) -> None:
        # Two-step submit's flip succeeded → the row is now SUBMITTED. Keeps the
        # existing record_ids/keys (crm_metadata merge) untouched.
        self._repo.upsert_outbound(
            entry.tenant,
            entry.provider,
            entry.session_id,
            {
                "status": CrmCallStatus.SUBMITTED,
                "crm_metadata": {"crm_status": "Submitted_vod"},
            },
        )

    def _link_started_call_sync(self, entry: CallLogEntry) -> None:
        # Seeds the session's OUTBOUND row with the call it was started for —
        # BEFORE any Save/Submit ever happens. `status` is left unset (None):
        # crm.py's get_form route already reconciles the live CRM status on
        # every load once external_call_id is present, so a stale/placeholder
        # status here would just be self-corrected a moment later — no need to
        # know or guess it up front. A later real Save/Submit's own
        # upsert_outbound (COALESCE) only fills in what's still null, so this
        # never overwrites an in-progress attempt's own fields.
        if not (entry.session_id and entry.external_call_id):
            return
        self._repo.upsert_outbound(
            entry.tenant,
            entry.provider,
            entry.session_id,
            {
                "external_call_id": entry.external_call_id,
                "provider_user_id": entry.provider_user_id,
            },
        )

    def _upsert_inbound_sync(self, entry: CallLogEntry) -> None:
        meta = dict(entry.crm_metadata or {})
        if entry.status:
            meta["crm_status"] = entry.status
        self._repo.upsert_inbound(
            entry.tenant,
            entry.provider,
            entry.external_call_id,
            {
                "provider_user_id": entry.provider_user_id,
                "status": from_crm_status(entry.status) or entry.status,
                "call_datetime": entry.call_datetime,
                "crm_metadata": meta,
            },
        )
