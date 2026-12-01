"""Read and write ``sessions`` rows (PostgreSQL).

Copied from ``libs/database/session_repository.py``. Each method gives the same
answer as the old function of the same name (API-shaped camelCase dicts).

Changes:
- Functions became methods of ``SessionRepository``, which is given the
  caller's session: a ``Session`` for the sync methods, an ``AsyncSession``
  for the ``*_async`` ones. Writes run in a savepoint and never commit; the
  caller's ``transaction()`` commits. A failed write rolls back only its
  savepoint and raises (or returns False) as before.
- Models come from ``control_plane.database.models.conversations``.
  ``post_call_feature_extractions`` (analytics) and ``crm_call_records``
  (call logging, no model yet) are read through lightweight Core tables, so
  only this feature's model file is imported; the SQL is the same.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from libs.logging.logging import get_logger
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from control_plane.database.models.conversations import Session as SessionModel
from control_plane.database.models.conversations import SessionExtract

logger = get_logger(__name__)

# Lightweight Core table for the one column this repo needs from
# crm_call_records — that table has no ORM model (see
# crm_call_records_repository.py, which reads it via raw SQL), so a full
# mapped class would be more machinery than a single-column join needs.
_CRM_CALL_RECORDS_OUTBOUND = sa_table(
    "crm_call_records",
    sa_column("session_id"),
    sa_column("tenant"),
    sa_column("direction"),
    sa_column("status"),
)

# Core table for the "any feature extraction for this session?" EXISTS; the
# model belongs to analytics (was ``PostCallFeatureExtraction``).
_POST_CALL_FEATURE_EXTRACTIONS = sa_table(
    "post_call_feature_extractions", sa_column("id"), sa_column("session_id")
)


def _datetime_to_ms(dt: datetime | None) -> int | None:
    """Convert timezone-aware datetime to milliseconds since epoch. Returns None if dt is None."""
    if dt is None:
        return None
    t = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return int(t.timestamp() * 1000)


def _ms_to_datetime(ms: int | None) -> datetime | None:
    """Convert milliseconds since epoch to UTC datetime. Returns None if ms is None."""
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _primary_hcp_from_hcps(hcps: Any) -> dict[str, Any]:
    """Get first HCP from hcps array for API backward compat (hcpMdmId, hcpName, etc.)."""
    if not hcps:
        return {}
    items = hcps if isinstance(hcps, list) else []
    if not items:
        return {}
    first = items[0]
    if not isinstance(first, dict):
        return {}
    return {
        "hcpMdmId": first.get("hcp_mdm_id") or first.get("hcpMdmId"),
        "hcpSiteId": first.get("hcp_site_id") or first.get("hcpSiteId"),
        "hcpCorpId": first.get("hcp_corp_id") or first.get("hcpCorpId"),
        "hcpName": first.get("hcp_name") or first.get("hcpName"),
    }


def _session_to_api_dict(row: SessionModel) -> dict[str, Any]:
    """Map Session model to API-shaped dict (camelCase keys). Derives primary HCP from hcps."""
    primary = _primary_hcp_from_hcps(row.hcps)
    return {
        "sessionId": row.session_id,
        "userId": row.user_id,
        "sessionType": row.session_type,
        "sessionTitle": row.session_title,
        "firstQuery": row.first_query,
        "providerUserId": row.provider_user_id,
        "callId": row.call_id,
        "messageCount": row.message_count or 0,
        "conversationTurns": row.conversation_turns or 0,
        "createdAt": _datetime_to_ms(row.created_at),
        "updatedAt": _datetime_to_ms(row.updated_at),
        "deletedAt": row.deleted_at_ms,
        "conversationSummary": row.conversation_summary,
        "rawConversationSummary": row.raw_conversation_summary,
        "actionableItems": row.actionable_items,
        "aeFlag": row.ae_flag,
        "pcFlag": row.pc_flag,
        "complianceFlags": row.compliance_flags,
        "complianceViolations": row.compliance_violations,
        "deviceMetadata": row.device_metadata,
        "hcps": row.hcps,
        "hcpMdmId": primary.get("hcpMdmId"),
        "hcpSiteId": primary.get("hcpSiteId"),
        "hcpCorpId": primary.get("hcpCorpId"),
        "hcpName": primary.get("hcpName"),
        "modeOfInteraction": row.mode_of_interaction,
        "originalSessionType": row.original_session_type,
        "tamUserIdProvided": row.tam_user_id_provided,
        "isTitleGenerated": row.is_title_generated,
        "logRating": row.log_rating,
        "insight": row.insight,
        "meetingDate": row.meeting_date,
        "meetingStartTime": row.meeting_start_time,
        "meetingEndTime": row.meeting_end_time,
        "meetingStartTimeUtc": row.meeting_start_time_utc,
        "meetingEndTimeUtc": row.meeting_end_time_utc,
        "meetingTimezone": row.meeting_timezone,
        "meetingLocation": row.meeting_location,
        "meetingDurationMinutes": row.meeting_duration_minutes,
        "meeting_duration_minutes": row.meeting_duration_minutes,
        "post_call_crm_logging_status": row.post_call_crm_logging_status,
        "aeReferenceNumber": row.ae_reference_number,
        "pcReferenceNumber": row.pc_reference_number,
        "brands": _json_safe(getattr(row, "brands", None)),
        "promptVariant": row.prompt_variant,
        "postCallDiscussionClassifications": _json_safe(
            getattr(row, "post_call_discussion_classifications", None)
        ),
        "mslInsights": row.msl_insights,
        "phrasesToRedact": row.phrases_to_redact,
        "source": row.source,
        "submissionStatus": row.submission_status,
        "submissionStatusUpdatedAt": row.submission_status_updated_at_ms,
    }


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Decimal):
        return float(obj) if obj % 1 else int(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _item_to_session_kwargs(item: dict[str, Any]) -> dict[str, Any] | None:
    """Build Session model kwargs from item dict (camelCase keys). Returns None if missing sessionId."""
    session_id = (item.get("sessionId") or "").strip()[:255]
    if not session_id:
        return None
    cr = (
        item.get("completeResponse")
        if isinstance(item.get("completeResponse"), dict)
        else {}
    )

    def _get(key: str, *alts: str) -> Any:
        v = item.get(key)
        for alt in alts:
            if v is not None:
                break
            v = item.get(alt)
        return v

    def _cr(key: str, *alts: str) -> Any:
        v = cr.get(key)
        for alt in alts:
            if v is not None:
                break
            v = cr.get(alt)
        return v

    def _to_int(x: Any) -> int | None:
        if x is None:
            return None
        if isinstance(x, Decimal):
            return int(x)
        try:
            return int(float(x))
        except (TypeError, ValueError):
            return None

    def _to_bool(x: Any) -> bool | None:
        if x is None:
            return None
        if isinstance(x, bool):
            return x
        if isinstance(x, str):
            return x.lower() in ("true", "1", "yes")
        return bool(x)

    def _str(v: Any, max_len: int | None = None) -> str | None:
        if v is None:
            return None
        s = str(v).strip() if not isinstance(v, str) else v.strip()
        if not s:
            return None
        if max_len and len(s) > max_len:
            return s[:max_len]
        return s

    post_call_discussion_classifications = _get(
        "postCallDiscussionClassifications",
        "post_call_discussion_classifications",
    )
    if post_call_discussion_classifications is None:
        post_call_discussion_classifications = _cr(
            "post_call_discussion_classifications",
            "postCallDiscussionClassifications",
        )

    out: dict[str, Any] = {
        "session_id": session_id,
        "user_id": _str(_get("userId"), 255),
        "session_type": _str(_get("sessionType"), 50),
        "session_title": _str(_get("sessionTitle"), 500),
        "first_query": _str(_get("firstQuery")),
        "provider_user_id": _str(_get("providerUserId"), 255),
        "call_id": _str(_get("callId"), 255),
        "message_count": _to_int(_get("messageCount")) or 0,
        "conversation_turns": _to_int(_get("conversationTurns")) or 0,
        "deleted_at_ms": _to_int(_get("deletedAt")),
        "conversation_summary": _str(_get("conversationSummary")),
        "raw_conversation_summary": _str(_get("rawConversationSummary")),
        "actionable_items": _json_safe(_get("actionableItems")),
        "ae_flag": _to_bool(_get("aeFlag")),
        "pc_flag": _to_bool(_get("pcFlag")),
        "confidential_competitor_information_flag": _to_bool(
            _cr(
                "confidential_competitor_information_flag",
                "confidentialCompetitorInformationFlag",
            )
        ),
        "meeting_duration_minutes": _to_int(
            _cr("meeting_duration_minutes", "meetingDurationMinutes")
        ),
        "meeting_format": _str(_cr("meeting_format", "meetingFormat"), 100),
        "off_label_flag": _to_bool(_cr("off_label_flag", "offLabelFlag")),
        "phrases_to_redact": _json_safe(_cr("phrases_to_redact", "phrasesToRedact")),
        "pii_flag": _to_bool(_cr("pii_flag", "piiFlag")),
        "device_metadata": _json_safe(_get("deviceMetadata")),
        "hcps": _json_safe(_get("hcps") or _cr("hcps")),
        "mode_of_interaction": _str(_get("modeOfInteraction"), 100),
        "original_session_type": _str(_get("originalSessionType"), 50),
        "tam_user_id_provided": _to_bool(_get("tamUserIdProvided")),
        "is_title_generated": _to_bool(_get("isTitleGenerated")),
        "log_rating": _json_safe(_get("logRating")),
        "insight": _json_safe(_get("insight")),
        "meeting_date": _str(
            _get("meetingDate") or _cr("meeting_date", "meetingDate"), 50
        ),
        "meeting_start_time": _str(
            _get("meetingStartTime") or _cr("meeting_time", "meetingTime"), 50
        ),
        "meeting_end_time": _str(_get("meetingEndTime"), 50),
        "meeting_start_time_utc": _str(_get("meetingStartTimeUtc"), 100),
        "meeting_end_time_utc": _str(_get("meetingEndTimeUtc"), 100),
        "meeting_timezone": _str(_get("meetingTimezone"), 100),
        "meeting_location": _str(
            _get("meetingLocation") or _cr("meeting_location", "meetingLocation"), 500
        ),
        "post_call_crm_logging_status": _str(
            _get("postCallCrmLoggingStatus", "post_call_crm_logging_status"), 50
        ),
        "ae_reference_number": _str(
            _get("aeReferenceNumber", "ae_reference_number"), 255
        ),
        "pc_reference_number": _str(
            _get("pcReferenceNumber", "pc_reference_number"), 255
        ),
        "brands": _json_safe(_get("brands") or _cr("brands")),
        "post_call_discussion_classifications": _json_safe(
            post_call_discussion_classifications
        ),
        "msl_insights": _str(_get("mslInsights", "msl_insights")),
        "source": _str(_get("source"), 50),
    }
    ca = _ms_to_datetime(_to_int(_get("createdAt")))
    ua = _ms_to_datetime(_to_int(_get("updatedAt")))
    if ca is not None:
        out["created_at"] = ca
    if ua is not None:
        out["updated_at"] = ua
    return out


# Map API (camelCase) field names to Session model column names
API_FIELD_TO_MODEL: dict[str, str] = {
    "sessionId": "session_id",
    "userId": "user_id",
    "sessionType": "session_type",
    "sessionTitle": "session_title",
    "firstQuery": "first_query",
    "providerUserId": "provider_user_id",
    "callId": "call_id",
    "messageCount": "message_count",
    "conversationTurns": "conversation_turns",
    "createdAt": "created_at",
    "updatedAt": "updated_at",
    "deletedAt": "deleted_at_ms",
    "conversationSummary": "conversation_summary",
    "rawConversationSummary": "raw_conversation_summary",
    "actionableItems": "actionable_items",
    "aeFlag": "ae_flag",
    "pcFlag": "pc_flag",
    "deviceMetadata": "device_metadata",
    "hcps": "hcps",
    "hcpMdmId": "hcp_mdm_id",
    "hcpSiteId": "hcp_site_id",
    "hcpCorpId": "hcp_corp_id",
    "hcpName": "hcp_name",
    "modeOfInteraction": "mode_of_interaction",
    "originalSessionType": "original_session_type",
    "tamUserIdProvided": "tam_user_id_provided",
    "isTitleGenerated": "is_title_generated",
    "logRating": "log_rating",
    "insight": "insight",
    "meetingDate": "meeting_date",
    "meetingStartTime": "meeting_start_time",
    "meetingEndTime": "meeting_end_time",
    "meetingStartTimeUtc": "meeting_start_time_utc",
    "meetingEndTimeUtc": "meeting_end_time_utc",
    "meetingTimezone": "meeting_timezone",
    "meetingLocation": "meeting_location",
    "postCallCrmLoggingStatus": "post_call_crm_logging_status",
    "post_call_crm_logging_status": "post_call_crm_logging_status",
    "aeReferenceNumber": "ae_reference_number",
    "pcReferenceNumber": "pc_reference_number",
    "brands": "brands",
    "postCallDiscussionClassifications": "post_call_discussion_classifications",
    "post_call_discussion_classifications": "post_call_discussion_classifications",
    "mslInsights": "msl_insights",
    "msl_insights": "msl_insights",
}


def _api_fields_to_model_updates(api_fields: dict[str, Any]) -> dict[str, Any]:
    """API (camelCase) fields -> model column updates (shared by the sync and
    async ``update_with_api_fields``; same mapping as before)."""
    model_updates: dict[str, Any] = {}
    for api_key, value in api_fields.items():
        model_key = API_FIELD_TO_MODEL.get(api_key, api_key)
        if model_key in {c.key for c in SessionModel.__table__.columns}:
            if (
                model_key in ("created_at", "updated_at")
                and value is not None
                and isinstance(value, int)
            ):
                model_updates[model_key] = _ms_to_datetime(value)
            else:
                model_updates[model_key] = value
    return model_updates


def _model_updates(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep model columns only; ms ints -> datetimes for created_at/updated_at
    (shared by the sync and async ``update``; same rules as before)."""
    model_keys = {c.key for c in SessionModel.__table__.columns}
    updates = {k: v for k, v in kwargs.items() if k in model_keys}
    for key in ("created_at", "updated_at"):
        if (
            key in updates
            and updates[key] is not None
            and isinstance(updates[key], int)
        ):
            updates[key] = _ms_to_datetime(updates[key])
    return updates


class SessionRepository:
    def __init__(self, session: Session | AsyncSession) -> None:
        self._session = session

    def get_by_session_id(self, session_id: str) -> dict[str, Any] | None:
        """Return session by session_id as API-shaped dict, or None."""
        if not session_id:
            return None
        db = self._session
        row = (
            db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
        )
        if not row:
            return None
        return _session_to_api_dict(row)

    def list_by_user_id(
        self,
        user_id: str,
        session_type: str | None = None,
        limit: int = 500,
        exclude_deleted: bool = True,
    ) -> list[dict[str, Any]]:
        """List sessions for user_id, optional session_type filter, ordered by created_at desc."""
        if not user_id:
            return []
        q = (
            select(SessionModel)
            .where(SessionModel.user_id == user_id)
            .order_by(SessionModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        if exclude_deleted:
            q = q.where(SessionModel.deleted_at_ms.is_(None))
        if session_type:
            q = q.where(SessionModel.session_type == session_type)
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    def list_sessions_created_in_range(
        self,
        since_ms: int,
        until_ms: int,
    ) -> list[dict[str, Any]]:
        """List sessions with created_at in [since_ms, until_ms] (ms since epoch). For analytics."""
        since_dt = _ms_to_datetime(since_ms)
        until_dt = _ms_to_datetime(until_ms)
        if not since_dt or not until_dt:
            return []
        q = (
            select(SessionModel)
            .where(
                SessionModel.created_at >= since_dt,
                SessionModel.created_at <= until_dt,
            )
            .order_by(SessionModel.created_at.asc())
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    def list_sessions_updated_in_range(
        self,
        since_ms: int,
        until_ms: int,
        user_id: str | None = None,
        exclude_deleted: bool = True,
    ) -> list[dict[str, Any]]:
        """List sessions with updated_at in [since_ms, until_ms] (ms since epoch)."""
        since_dt = _ms_to_datetime(since_ms)
        until_dt = _ms_to_datetime(until_ms)
        if not since_dt or not until_dt:
            return []
        q = (
            select(SessionModel)
            .where(
                SessionModel.updated_at >= since_dt,
                SessionModel.updated_at <= until_dt,
            )
            .order_by(SessionModel.updated_at.asc().nulls_last())
        )
        if user_id:
            q = q.where(SessionModel.user_id == user_id)
        if exclude_deleted:
            q = q.where(SessionModel.deleted_at_ms.is_(None))
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    def list_all_sessions(self, limit: int = 50000) -> list[dict[str, Any]]:
        """List sessions for analytics, ordered by created_at desc. Limited by limit."""
        q = (
            select(SessionModel)
            .order_by(SessionModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        result = self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    def upsert_from_item(self, item: dict[str, Any]) -> bool:
        """Create or update session in PG from item dict (camelCase keys). Returns True on success."""
        kwargs = _item_to_session_kwargs(item)
        if not kwargs:
            return False
        db = self._session
        with db.begin_nested():
            existing = (
                db.query(SessionModel)
                .filter(SessionModel.session_id == kwargs["session_id"])
                .first()
            )
            if existing:
                for k, v in kwargs.items():
                    setattr(existing, k, v)
            else:
                db.add(SessionModel(**kwargs))
        return True

    def update_with_api_fields(
        self, session_id: str, api_fields: dict[str, Any]
    ) -> bool:
        """Update session with API-shaped fields (camelCase keys). Maps to model columns."""
        return self.update(session_id, **_api_fields_to_model_updates(api_fields))

    def update(self, session_id: str, **kwargs: Any) -> bool:
        """Update session by session_id. Only provided fields are updated. Returns True if session existed."""
        if not session_id:
            return False
        updates = _model_updates(kwargs)
        if not updates:
            return True
        db = self._session
        with db.begin_nested():
            row = (
                db.query(SessionModel)
                .filter(SessionModel.session_id == session_id)
                .first()
            )
            if not row:
                return False
            for k, v in updates.items():
                setattr(row, k, v)
        return True

    # ---------- Async (for async callers) ----------

    async def get_by_session_id_async(self, session_id: str) -> dict[str, Any] | None:
        """Async: return session by session_id as API-shaped dict, or None."""
        if not session_id:
            return None
        q = select(SessionModel).where(SessionModel.session_id == session_id)
        result = await self._session.execute(q)
        row = result.scalars().first()
        if not row:
            return None
        return _session_to_api_dict(row)

    async def store_call_id_async(
        self, session_id: str, user_id: str, call_id: str
    ) -> bool:
        """Store a voice call ID only on an active session owned by this user.

        Use a Core UPDATE so linking a call does not load unrelated session
        columns, and check ownership in the same statement as the write.
        """
        if not session_id or not user_id or not call_id:
            return False
        sessions = SessionModel.__table__
        statement = (
            sessions.update()
            .where(
                sessions.c.session_id == session_id,
                sessions.c.user_id == user_id,
                sessions.c.deleted_at_ms.is_(None),
            )
            .values(call_id=call_id, updated_at=datetime.now(timezone.utc))
            .returning(sessions.c.session_id)
        )
        async with self._session.begin_nested():
            result = await self._session.execute(statement)
            stored = result.scalar_one_or_none() is not None
        return stored

    async def list_by_user_id_async(
        self,
        user_id: str,
        session_type: str | None = None,
        limit: int = 500,
        exclude_deleted: bool = True,
    ) -> list[dict[str, Any]]:
        """Async: list sessions for user_id, optional session_type filter, ordered by created_at desc."""
        if not user_id:
            return []
        q = (
            select(SessionModel)
            .where(SessionModel.user_id == user_id)
            .order_by(SessionModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        if exclude_deleted:
            q = q.where(SessionModel.deleted_at_ms.is_(None))
        if session_type:
            q = q.where(SessionModel.session_type == session_type)
        result = await self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    async def list_by_user_id_with_crm_status_async(
        self,
        user_id: str,
        tenant: str,
        limit: int = 500,
        exclude_deleted: bool = True,
    ) -> list[dict[str, Any]]:
        """Async: list sessions for user_id together with both "was this call
        submitted?" signals, in one round-trip instead of separate batched lookups.

        Two signals, in precedence order:

        1. ``crmCallStatus`` — the raw ``crm_call_records.status`` from this
           session's own outbound row, LEFT JOINed in (None when the session never
           touched the CRM log). ``"SUBMITTED"`` here wins outright.
        2. ``postCallFeatureExtracted`` — a bool: does any
           ``post_call_feature_extractions`` (PCFE) row exist for this session?
           Used as the fallback when the CRM says anything other than SUBMITTED
           (or says nothing at all). A PCFE row is only ever written off the back
           of PATCH ``/session/{id}/conversation-summary`` ("Agree & Submit") —
           end-of-call auto-extraction is disabled (see stage 4b in
           ``vapi_processors/eoc_processor.py``) — so row-exists means the rep
           submitted the call. That is what makes this the right fallback for reps
           with no CRM integration at all, who never get a crm_call_records row.

        The PCFE signal is a **correlated EXISTS select column, deliberately not a
        join**: PCFE holds up to one row per (session, brand) — four brands for
        heme — so joining it would fan each session out into duplicate list rows.
        EXISTS collapses that to one boolean per session and short-circuits on the
        index over ``post_call_feature_extractions.session_id``, evaluated only for
        the rows this page actually returns.

        The CRM join matches crm_call_records_repository.find_outbound_records_for_sessions
        in NOT filtering by provider: only one provider value is ever written per
        tenant today, so this can't fan a session out into duplicate rows. If
        that changes, this join needs a provider filter (or "most-advanced-wins"
        collapsing) to stay 1:1 with sessions.

        ``tenant`` is normalized (stripped + lowercased) to match the write side,
        which lowercases before storing (see ``src/integrations/v2/routes/crm.py``);
        without it, case or whitespace drift in the caller's tenant makes the CRM
        join silently match nothing. Normalizing the Python-side parameter rather
        than wrapping the column in SQL ``lower()`` keeps the index usable.
        """
        if not user_id:
            return []
        tenant = (tenant or "").strip().lower()
        join_condition = and_(
            _CRM_CALL_RECORDS_OUTBOUND.c.session_id == SessionModel.session_id,
            _CRM_CALL_RECORDS_OUTBOUND.c.tenant == tenant,
            _CRM_CALL_RECORDS_OUTBOUND.c.direction == "outbound",
        )
        pcfe_exists = (
            select(_POST_CALL_FEATURE_EXTRACTIONS.c.id)
            .where(
                _POST_CALL_FEATURE_EXTRACTIONS.c.session_id == SessionModel.session_id
            )
            .exists()
            .label("postCallFeatureExtracted")
        )
        q = (
            select(SessionModel, _CRM_CALL_RECORDS_OUTBOUND.c.status, pcfe_exists)
            .outerjoin(_CRM_CALL_RECORDS_OUTBOUND, join_condition)
            .where(SessionModel.user_id == user_id)
            .order_by(SessionModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        if exclude_deleted:
            q = q.where(SessionModel.deleted_at_ms.is_(None))
        result = await self._session.execute(q)
        rows = result.all()
        out = []
        for session_row, crm_status, pcfe_flag in rows:
            item = _session_to_api_dict(session_row)
            item["crmCallStatus"] = crm_status
            item["postCallFeatureExtracted"] = bool(pcfe_flag)
            out.append(item)
        return out

    async def list_by_user_id_v2_async(
        self,
        user_id: str,
        tenant: str,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Async: one page of the user's non-deleted sessions for GET /api/v2/session,
        plus the total count.

        Same CRM / PCFE submitted signals as ``list_by_user_id_with_crm_status_async``,
        plus ``extractHcps`` / ``extractAccount`` (session_extracts payload; 1:1 on
        unique session_id, so no fan-out). Pinned sessions (``sessions.pin_flag``)
        sort first, each group newest first. The v1 "post_call without callId" filter is applied in SQL so
        page sizes and the total stay correct.
        """
        if not user_id:
            return [], 0
        tenant = (tenant or "").strip().lower()
        filters = (
            SessionModel.user_id == user_id,
            SessionModel.deleted_at_ms.is_(None),
            or_(
                SessionModel.session_type.is_distinct_from("post_call"),
                func.coalesce(SessionModel.call_id, "") != "",
            ),
        )
        join_condition = and_(
            _CRM_CALL_RECORDS_OUTBOUND.c.session_id == SessionModel.session_id,
            _CRM_CALL_RECORDS_OUTBOUND.c.tenant == tenant,
            _CRM_CALL_RECORDS_OUTBOUND.c.direction == "outbound",
        )
        pcfe_exists = (
            select(_POST_CALL_FEATURE_EXTRACTIONS.c.id)
            .where(
                _POST_CALL_FEATURE_EXTRACTIONS.c.session_id == SessionModel.session_id
            )
            .exists()
        )
        q = (
            select(
                SessionModel,
                _CRM_CALL_RECORDS_OUTBOUND.c.status,
                pcfe_exists,
                SessionExtract.payload["hcps"],
                SessionExtract.payload["account"],
            )
            .outerjoin(_CRM_CALL_RECORDS_OUTBOUND, join_condition)
            .outerjoin(
                SessionExtract,
                SessionExtract.session_id == SessionModel.session_id,
            )
            .where(*filters)
            .order_by(
                SessionModel.pin_flag.desc(),
                SessionModel.created_at.desc().nulls_last(),
            )
            .limit(limit)
            .offset(offset)
        )
        count_q = select(func.count()).select_from(SessionModel).where(*filters)
        total = (await self._session.execute(count_q)).scalar() or 0
        rows = (await self._session.execute(q)).all()
        out = []
        for session_row, crm_status, pcfe_flag, hcps, account in rows:
            item = _session_to_api_dict(session_row)
            item["crmCallStatus"] = crm_status
            item["postCallFeatureExtracted"] = bool(pcfe_flag)
            item["pinFlag"] = bool(session_row.pin_flag)
            item["extractHcps"] = hcps
            item["extractAccount"] = account
            out.append(item)
        return out, total

    async def set_pin_flag_async(
        self, session_id: str, user_id: str, pinned: bool
    ) -> bool:
        """Pin / unpin the user's session; False when the session doesn't exist,
        isn't the user's, or is deleted.

        Raw SQL on purpose: the ORM ``onupdate`` on updated_at doesn't fire, so
        pinning doesn't change the session's last_modified.
        """
        sql = text(
            "UPDATE sessions SET pin_flag = :pinned "
            "WHERE session_id = :session_id AND user_id = :user_id "
            "AND deleted_at_ms IS NULL"
        )
        params = {"pinned": pinned, "session_id": session_id, "user_id": user_id}
        async with self._session.begin_nested():
            result = await self._session.execute(sql, params)
        return bool(result.rowcount)

    async def set_submission_status_async(self, session_id: str, status: str) -> bool:
        """Write sessions.submission_status (+ its timestamp); False when the write
        failed or the session doesn't exist. Never raises — errors are logged.

        Raw SQL for the same reason as ``set_pin_flag_async``: a status change must
        not bump updated_at (it drives last_modified / list ordering).
        """
        sql = text(
            "UPDATE sessions SET submission_status = :status, "
            "submission_status_updated_at_ms = :now_ms "
            "WHERE session_id = :session_id"
        )
        params = {
            "status": status,
            "now_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
            "session_id": session_id,
        }
        try:
            async with self._session.begin_nested():
                result = await self._session.execute(sql, params)
            return bool(result.rowcount)
        except Exception as e:
            logger.warning(
                "failed to set submission_status=%s for session=%s: %s",
                status,
                session_id,
                e,
            )
            return False

    async def list_sessions_created_in_range_async(
        self,
        since_ms: int,
        until_ms: int,
    ) -> list[dict[str, Any]]:
        """Async: list sessions with created_at in [since_ms, until_ms] (ms since epoch)."""
        since_dt = _ms_to_datetime(since_ms)
        until_dt = _ms_to_datetime(until_ms)
        if not since_dt or not until_dt:
            return []
        q = (
            select(SessionModel)
            .where(
                SessionModel.created_at >= since_dt,
                SessionModel.created_at <= until_dt,
            )
            .order_by(SessionModel.created_at.asc())
        )
        result = await self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    async def list_all_sessions_async(self, limit: int = 50000) -> list[dict[str, Any]]:
        """Async: list sessions for analytics, ordered by created_at desc."""
        q = (
            select(SessionModel)
            .order_by(SessionModel.created_at.desc().nulls_last())
            .limit(limit)
        )
        result = await self._session.execute(q)
        rows = result.scalars().all()
        return [_session_to_api_dict(r) for r in rows]

    async def upsert_from_item_async(self, item: dict[str, Any]) -> bool:
        """Async: create or update session in PG from item dict (camelCase keys). Returns True on success."""
        kwargs = _item_to_session_kwargs(item)
        if not kwargs:
            return False
        db = self._session
        async with db.begin_nested():
            q = select(SessionModel).where(
                SessionModel.session_id == kwargs["session_id"]
            )
            result = await db.execute(q)
            existing = result.scalars().first()
            if existing:
                for k, v in kwargs.items():
                    setattr(existing, k, v)
            else:
                db.add(SessionModel(**kwargs))
        return True

    async def update_async(self, session_id: str, **kwargs: Any) -> bool:
        """Async: update session by session_id. Returns True if session existed."""
        if not session_id:
            return False
        updates = _model_updates(kwargs)
        if not updates:
            return True
        db = self._session
        async with db.begin_nested():
            q = select(SessionModel).where(SessionModel.session_id == session_id)
            result = await db.execute(q)
            row = result.scalars().first()
            if not row:
                return False
            for k, v in updates.items():
                setattr(row, k, v)
        return True

    async def update_with_api_fields_async(
        self, session_id: str, api_fields: dict[str, Any]
    ) -> bool:
        """Async: update session with API-shaped fields (camelCase keys)."""
        return await self.update_async(
            session_id, **_api_fields_to_model_updates(api_fields)
        )


# ---------- Session-search hit mapping (backend-agnostic) ----------
#
# These helpers map a Session row to the legacy OpenSearch ``_source`` shape so any
# search backend (e.g. the ClientA Postgres provider) can return the same envelope the
# frontend already expects. They are tenant-agnostic and intentionally live in the
# shared repository layer; the actual query logic lives in each search provider.


def _hcp_names_from_row(hcps: Any) -> list[str]:
    """Extract non-empty HCP names from the hcps JSONB array.

    Reads both snake_case (hcp_name) and camelCase (hcpName) keys to match
    _primary_hcp_from_hcps and cover migrated/legacy rows.
    """
    if not isinstance(hcps, list):
        return []
    names: list[str] = []
    for h in hcps:
        if not isinstance(h, dict):
            continue
        name = h.get("hcp_name") or h.get("hcpName")
        if name:
            names.append(name)
    return names


def _row_to_search_hit(row: SessionModel) -> dict[str, Any]:
    """Map a Session row to the hit shape the /search frontend expects.

    Mirrors the legacy OpenSearch ``_source`` document keys so the API response
    contract is unchanged. ``conversation_content`` and ``document_names`` are not
    stored as session columns, so the former is omitted (it was excluded from
    OpenSearch results anyway) and the latter is returned empty.
    """
    return {
        "user_id": row.user_id,
        "session_id": row.session_id,
        "tam_user_id": row.provider_user_id,
        "tam_name": None,
        "session_type": row.session_type,
        "session_title": row.session_title,
        "session_created_date": (
            row.created_at.isoformat() if row.created_at else None
        ),
        "session_updated_date": (
            row.updated_at.isoformat() if row.updated_at else None
        ),
        "session_summary": row.conversation_summary or row.raw_conversation_summary,
        "hcp_names": _hcp_names_from_row(row.hcps),
        "document_names": [],
    }
