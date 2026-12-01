"""
Post-call feature extraction repository: upsert operations for post_call_feature_extractions.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import text

from libs.database.sync_models import PostCallFeatureExtraction, Run, Session
from libs.database.sync_session import AsyncSessionLocal, SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _redact_text(text: str, phrases: List[str]) -> str:
    """Replace each phrase in a plain text string with [REDACTED].

    Mirrors the regex logic in libs/workflow/helpers/redaction.py but operates
    on a plain string instead of the transcript list-of-dicts format, and
    replaces matches entirely (no anchor tags).
    """
    if not text or not phrases:
        return text

    escaped = [
        re.escape(p.strip()) for p in phrases if isinstance(p, str) and p.strip()
    ]
    if not escaped:
        return text

    pattern = re.compile("|".join(f"({p})" for p in escaped), re.IGNORECASE)
    return pattern.sub("[REDACTED]", text)


def resolve_wwid(user_email: str, session_factory=None) -> Optional[str]:
    """Return terr_emp_wwid for the rep from hcp_alignment using their email, or None."""
    logger.info("[resolve_wwid] input email: %s", user_email)
    if not user_email:
        logger.warning("[resolve_wwid] no email provided, returning None")
        return None
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        row = db.execute(
            text(
                "SELECT terr_emp_wwid FROM hcp_alignment WHERE LOWER(terr_emp_email_address) = LOWER(:email) LIMIT 1"
            ),
            {"email": user_email},
        ).fetchone()
        logger.info("[resolve_wwid] query result: %s", row)
        wwid = str(row[0]) if row and row[0] else None
        logger.info("[resolve_wwid] resolved wwid: %s", wwid)
        return wwid
    finally:
        db.close()


def resolve_run_id(session_id: str, session_factory=None) -> Optional[str]:
    """Return the latest run_id for a session from the runs table, or None if not found."""
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        latest_run = (
            db.query(Run)
            .filter(Run.session_id == session_id)
            .order_by(Run.created_at.desc())
            .first()
        )
        return latest_run.run_id if latest_run else None
    finally:
        db.close()


def compute_voice_call_duration(
    session_id: str, run_id: Optional[str] = None, session_factory=None
) -> Optional[float]:
    """Compute voice call duration in seconds as sessions.created_at - runs.created_at.

    Returns None if either timestamp is missing or no matching run is found.
    """
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        session_row = (
            db.query(Session.created_at)
            .filter(Session.session_id == session_id)
            .first()
        )
        if not session_row or not session_row[0]:
            return None

        run_query = db.query(Run.created_at).filter(Run.session_id == session_id)
        if run_id:
            run_query = run_query.filter(Run.run_id == run_id)
        run_row = run_query.order_by(Run.created_at.desc()).first()
        if not run_row or not run_row[0]:
            return None

        delta = (session_row[0] - run_row[0]).total_seconds()
        return round(abs(delta), 2)
    except Exception as e:
        logger.warning(
            "Failed to compute voice_call_duration for session %s: %s",
            session_id,
            e,
        )
        return None
    finally:
        db.close()


def exists_for_session(session_id: str, session_factory=None) -> bool:
    """Return True if a feature extraction record already exists for this session."""
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        return (
            db.query(PostCallFeatureExtraction.session_id)
            .filter(PostCallFeatureExtraction.session_id == session_id)
            .first()
        ) is not None
    finally:
        db.close()


def get_latest_for_session(
    session_id: str,
    session_factory=None,
) -> Optional[Dict[str, Any]]:
    """Return the latest PCFE row for a session.

    A single session can produce up to 4 PCFE rows (one per brand for Heme
    reps), but the transcript and summary are identical across them — they
    are derived from the same source webhook. We pick the most recent row
    by descending ``id`` (which is an auto-increment Identity) so the
    compliance judge sees the freshest copy without having to merge across
    brands. Mirrors the ``ORDER BY id DESC LIMIT 1`` lateral join in
    ``libs/tenant_configs/clienta/compliance/compliance_repository.py``.

    Returns ``None`` when no PCFE row exists for the session yet — the
    caller (compliance judge) should skip and log rather than raise.
    """
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        row = (
            db.query(
                PostCallFeatureExtraction.transcript,
                PostCallFeatureExtraction.summary,
                PostCallFeatureExtraction.brand,
                PostCallFeatureExtraction.user_id,
            )
            .filter(PostCallFeatureExtraction.session_id == session_id)
            .order_by(PostCallFeatureExtraction.id.desc())
            .first()
        )
        if row is None:
            return None
        return {
            "transcript": row[0],
            "summary": row[1],
            "brand": row[2],
            "user_id": row[3],
        }
    finally:
        db.close()


_RESOLVE_REP_PROVIDER_USER_ID_SQL = text(
    """
    SELECT u.provider_user_id
    FROM post_call_feature_extractions pcfe
    LEFT JOIN sessions s
      ON s.session_id = pcfe.session_id
    JOIN users u
      ON u.tenant_id = (SELECT id FROM tenants WHERE tenant_name = :tenant_name)
     AND (
          lower(u.email_id)  = lower(s.provider_user_id)
       OR u.provider_user_id = pcfe.user_id
       OR u.auth_broker_sub  = pcfe.user_id
       OR u.email_id         = lower(pcfe.user_id)
     )
    WHERE pcfe.session_id = :session_id
    ORDER BY pcfe.id DESC
    LIMIT 1
    """
)


def resolve_rep_provider_user_id_for_session(
    session_id: str,
    tenant_name: str,
    session_factory=None,
) -> Optional[str]:
    """Resolve the rep's canonical ``users.provider_user_id`` for a session.

    ``pcfe.user_id`` is persisted as ``wwid or rep_email`` (see the ClientA
    feature extractor's ``build_output_record(user_id=wwid or rep_email)``
    call), so it cannot be matched directly against
    ``users.provider_user_id``: for ClientA the ``provider_user_id`` is the rep
    email, so a wwid-encoded ``pcfe.user_id`` never matches and a persona
    lookup keyed on it silently misses (persona_code stays ``None`` and the
    judge falls back to full strictness).

    Mirror the user resolution the analytics join
    (``_JOINED_FOR_TENANT_SQL``) already uses: match the ``users`` row by
    the session's ``provider_user_id`` (the rep email) or by whichever
    encoding is stored on ``pcfe.user_id`` (provider_user_id /
    auth_broker_sub / email_id), then return that user's canonical
    ``provider_user_id`` so a downstream persona lookup keyed on
    ``provider_user_id`` resolves reliably.

    Returns ``None`` when no matching user row exists.
    """
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        row = db.execute(
            _RESOLVE_REP_PROVIDER_USER_ID_SQL,
            {"session_id": session_id, "tenant_name": tenant_name},
        ).fetchone()
        return row[0] if row and row[0] else None
    finally:
        db.close()


_JOINED_FOR_TENANT_SQL = text(
    """
    SELECT
        pcfe.session_id                 AS session_id,
        pcfe.run_id                     AS run_id,
        pcfe.user_id                    AS user_id,
        pcfe.recorded_at                AS recorded_at,
        pcfe.brand                      AS brand,
        pcfe.extractions                AS extractions,
        pcfe.summary                    AS summary,
        pcfe.transcript                 AS transcript,
        pcfe.is_fully_valid             AS is_fully_valid,
        pcfe.duration                   AS duration,
        pcfe.mode_of_meetings           AS mode_of_meetings,
        pcfe.hcp_details                AS hcp_details,
        pcfe.created_at                 AS pcfe_created_at,
        pcfe.updated_at                 AS pcfe_updated_at,
        s.meeting_format                AS meeting_format,
        s.session_type                  AS session_type,
        u.persona                       AS persona,
        s.mode_of_interaction           AS mode_of_interaction,
        s.insight                       AS insight,
        s.created_at                    AS session_created_at,
        s.updated_at                    AS session_updated_at,
        s.provider_user_id              AS session_provider_user_id,
        r.session_duration              AS vapi_duration_seconds,
        r.created_at                    AS run_created_at,
        r.updated_at                    AS run_updated_at,
        u.id                            AS users_row_id,
        u.first_name                    AS first_name,
        u.last_name                     AS last_name,
        u.email_id                      AS email_id,
        u.auth_broker_sub               AS auth_broker_sub,
        u.provider_user_id              AS user_provider_user_id,
        u.tenant_id                     AS tenant_id
    FROM post_call_feature_extractions pcfe
    LEFT JOIN sessions s
      ON s.session_id = pcfe.session_id
    LEFT JOIN runs r
      ON r.session_id = pcfe.session_id
     AND r.run_id     = pcfe.run_id
    LEFT JOIN users u
      ON u.tenant_id = (SELECT id FROM tenants WHERE tenant_name = :tenant_name)
     AND (
          lower(u.email_id)  = lower(s.provider_user_id)
       OR u.provider_user_id = pcfe.user_id
       OR u.auth_broker_sub  = pcfe.user_id
       OR u.email_id         = lower(pcfe.user_id)
     )
    WHERE pcfe.recorded_at >= :start_iso
      AND pcfe.recorded_at <  :end_iso
    ORDER BY pcfe.recorded_at ASC
    """
)


def _fmt_dt_iso(dt: datetime) -> str:
    """Format a datetime for comparison against pcfe.recorded_at (stored as ISO text).

    Always emits UTC ``Z``-suffixed text so the lexical comparison against
    ``pcfe.recorded_at`` (which is stored UTC-formatted) is timezone-stable
    regardless of the server's local timezone. Previously this called
    ``dt.astimezone()`` with no argument, which converts to the server's
    local TZ — on a non-UTC server that produces an offset-suffixed string
    like ``2026-04-02T05:30:00+0530`` and the lexical comparison silently
    drops rows on the leading edge of the requested window (the actual
    window slides by the local UTC offset).
    """
    if dt.tzinfo is None:
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def get_joined_for_tenant_async(
    tenant_name: str,
    start_dt: datetime,
    end_dt: datetime,
) -> Sequence[Any]:
    """Return PCFE rows joined to sessions + users, scoped to a tenant and window.

    The join aliases duplicate column names across the three tables (both
    ``sessions`` and ``users`` carry ``created_at``/``updated_at`` etc.) so
    callers get a single flat row per PCFE record with no ``__2``/``__3``
    suffixes.

    Filtering:
      - ``tenant_name`` — resolves to ``users.tenant_id`` via ``tenants``; since
        the app runs inside a tenant-specific PG schema this is redundant but
        still correct.
      - ``start_dt``/``end_dt`` — compared against ``pcfe.recorded_at`` as ISO
        strings (half-open interval ``[start, end)``).

    Returns SQLAlchemy ``Row`` objects; access fields by attribute
    (``row.session_id``, ``row.first_name``, ``row.meeting_format``, etc.).
    """
    start_iso = _fmt_dt_iso(start_dt)
    end_iso = _fmt_dt_iso(end_dt)
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            _JOINED_FOR_TENANT_SQL,
            {
                "tenant_name": tenant_name,
                "start_iso": start_iso,
                "end_iso": end_iso,
            },
        )
        return result.all()


def upsert(session_id: str, record: Dict[str, Any], session_factory=None) -> None:
    """Upsert a post-call feature extraction record into the database.

    Args:
        session_id: Session business key.
        record: Output record as built by build_output_record() in feature_extractor.py.
            record["run_id"] must already be resolved before calling (use resolve_run_id).
        session_factory: SQLAlchemy sessionmaker to use. Defaults to SyncSessionLocal.
    """
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        run_id = record.get("run_id")
        brand = record.get("brand")

        # Filter by (session_id, brand) so multi-product sessions (e.g. heme)
        # each get their own row rather than overwriting each other.
        query = db.query(PostCallFeatureExtraction).filter(
            PostCallFeatureExtraction.session_id == session_id
        )
        if brand:
            query = query.filter(PostCallFeatureExtraction.brand == brand)
        existing: Optional[PostCallFeatureExtraction] = query.first()

        phrases = record.get("phrases_redacted") or []
        redacted_summary = _redact_text(record.get("summary") or "", phrases)
        redacted_transcript = _redact_text(record.get("transcript") or "", phrases)

        if existing:
            existing.run_id = run_id
            existing.user_id = record.get("user_id")
            existing.recorded_at = record.get("timestamp")
            existing.brand = brand
            existing.hcp_details = record.get("hcp_details")
            existing.mode_of_meetings = record.get("mode_of_meetings")
            existing.duration = record.get("duration")
            existing.summary = redacted_summary
            existing.transcript = redacted_transcript
            existing.is_fully_valid = record.get("is_fully_valid")
            existing.extractions = record.get("extractions")
            existing.voice_call_duration = record.get("voice_call_duration")
        else:
            row = PostCallFeatureExtraction(
                session_id=session_id,
                run_id=run_id,
                user_id=record.get("user_id"),
                recorded_at=record.get("timestamp"),
                brand=record.get("brand"),
                hcp_details=record.get("hcp_details"),
                mode_of_meetings=record.get("mode_of_meetings"),
                duration=record.get("duration"),
                summary=redacted_summary,
                transcript=redacted_transcript,
                is_fully_valid=record.get("is_fully_valid"),
                extractions=record.get("extractions"),
                voice_call_duration=record.get("voice_call_duration"),
            )
            db.add(row)

        db.commit()
        logger.info("Feature extraction upserted to DB for session %s", session_id)
    except Exception as e:
        db.rollback()
        logger.error(
            "Error upserting feature extraction to DB for session %s: %s", session_id, e
        )
        raise
    finally:
        db.close()
