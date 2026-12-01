"""
Polaris post-call repository: TAM-end-user-scoped reads of post-call sessions.

ENG-465: Polaris reads existing post-call data (sessions.conversation_summary,
sessions.hcps) for insights — no new persistence pipeline. Tenant scoping is
done by joining sessions.user_id (Cognito sub) -> users.auth_broker_sub ->
users.tenant_id, since `sessions` has no tenant_id column.

Rep scoping: results are restricted to sessions whose owning user is a TAM
end-user — `users.persona = 'tam'` AND `roles.role_name = 'user'`. This
mirrors the CTE wrap on the query_db path so the parameterised tools never
surface admin-impersonation sessions or non-TAM rep activity.

v1 is summary-only. Transcript/runs access is out of scope.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import and_, select
from sqlalchemy.dialects.postgresql import JSONB

from libs.database.sync_models import Role, User
from libs.database.sync_models import Session as SessionModel
from libs.database.sync_session import AsyncSessionLocal
from libs.database.tenant_repository import get_tenant_id_by_name
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Hard caps — protect agent context from blowing up on a wide query.
DEFAULT_LIMIT = 25
MAX_LIMIT = 50


def _clamp_limit(limit: Optional[int]) -> int:
    if limit is None:
        return DEFAULT_LIMIT
    if limit < 1:
        return 1
    return min(limit, MAX_LIMIT)


def _slim_session_dict(row: SessionModel) -> dict[str, Any]:
    """Compact, LLM-friendly representation for list views."""
    return {
        "session_id": row.session_id,
        "session_type": row.session_type,
        "provider_user_id": row.provider_user_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "meeting_date": row.meeting_date,
        "meeting_duration_minutes": row.meeting_duration_minutes,
        "conversation_summary": row.conversation_summary,
        "hcps": _slim_hcps(row.hcps),
        "brands": row.brands,
        "ae_flag": row.ae_flag,
        "pc_flag": row.pc_flag,
    }


def _full_session_dict(row: SessionModel) -> dict[str, Any]:
    """Full single-session view for get_post_call_session."""
    return {
        "session_id": row.session_id,
        "session_type": row.session_type,
        "provider_user_id": row.provider_user_id,
        "user_id": row.user_id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "session_title": row.session_title,
        "first_query": row.first_query,
        "conversation_summary": row.conversation_summary,
        "raw_conversation_summary": row.raw_conversation_summary,
        "actionable_items": row.actionable_items,
        "hcps": row.hcps,
        "brands": row.brands,
        "meeting_date": row.meeting_date,
        "meeting_start_time": row.meeting_start_time,
        "meeting_end_time": row.meeting_end_time,
        "meeting_timezone": row.meeting_timezone,
        "meeting_duration_minutes": row.meeting_duration_minutes,
        "meeting_format": row.meeting_format,
        "meeting_location": row.meeting_location,
        "mode_of_interaction": row.mode_of_interaction,
        "log_rating": row.log_rating,
        "ae_flag": row.ae_flag,
        "pc_flag": row.pc_flag,
        "off_label_flag": row.off_label_flag,
        "compliance_flags": row.compliance_flags,
        "post_call_crm_logging_status": row.post_call_crm_logging_status,
        "source": row.source,
    }


def _slim_hcps(hcps: Any) -> list[dict[str, Any]]:
    """Return only id/name fields per HCP — drop noisier nested data for list view."""
    if not isinstance(hcps, list):
        return []
    out: list[dict[str, Any]] = []
    for item in hcps:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "hcp_mdm_id": item.get("hcp_mdm_id"),
                "hcp_site_id": item.get("hcp_site_id"),
                "hcp_corp_id": item.get("hcp_corp_id"),
                "hcp_name": item.get("hcp_name"),
            }
        )
    return out


async def search_post_call_sessions(
    tenant_name: str,
    *,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    provider_user_id: Optional[str] = None,
    hcp_mdm_id: Optional[str] = None,
    hcp_site_id: Optional[str] = None,
    summary_contains: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """TAM-end-user-scoped search over post-call sessions.

    Tenant scoping: sessions.user_id = users.auth_broker_sub, where users.tenant_id
    matches the caller's tenant. Only session_type='post_call' rows are returned.

    Rep scoping: the owning user must have `persona='tam'` AND `roles.role_name='user'`
    — admin-impersonation sessions and non-TAM (MSL/TLL) rep sessions are excluded.

    Returns a list of slim session dicts ordered by created_at desc.
    """
    capped = _clamp_limit(limit)
    logger.info(
        "[polaris.post_call.search] tenant=%s start=%s end=%s rep=%s "
        "hcp_mdm=%s site=%s summary_q=%r limit=%d",
        tenant_name,
        start_date.isoformat() if start_date else None,
        end_date.isoformat() if end_date else None,
        provider_user_id,
        hcp_mdm_id,
        hcp_site_id,
        summary_contains,
        capped,
    )

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.post_call.search] unknown tenant_name=%r — returning []",
            tenant_name,
        )
        return []

    conditions = [
        User.tenant_id == tenant_uuid,
        User.persona == "tam",
        Role.role_name == "user",
        SessionModel.session_type == "post_call",
        SessionModel.deleted_at_ms.is_(None),
    ]

    if start_date is not None:
        if start_date.tzinfo is None:
            start_date = start_date.replace(tzinfo=timezone.utc)
        conditions.append(SessionModel.created_at >= start_date)
    if end_date is not None:
        if end_date.tzinfo is None:
            end_date = end_date.replace(tzinfo=timezone.utc)
        conditions.append(SessionModel.created_at < end_date)
    if provider_user_id:
        conditions.append(SessionModel.provider_user_id == provider_user_id)
    if summary_contains:
        # Case-insensitive substring on the post-call summary
        conditions.append(
            SessionModel.conversation_summary.ilike(f"%{summary_contains}%")
        )
    if hcp_mdm_id:
        # JSONB containment: hcps array has at least one element with this mdm id
        conditions.append(
            SessionModel.hcps.cast(JSONB).contains([{"hcp_mdm_id": hcp_mdm_id}])
        )
    if hcp_site_id:
        conditions.append(
            SessionModel.hcps.cast(JSONB).contains([{"hcp_site_id": hcp_site_id}])
        )

    stmt = (
        select(SessionModel)
        .join(User, User.auth_broker_sub == SessionModel.user_id)
        .join(Role, Role.id == User.role_id)
        .where(and_(*conditions))
        .order_by(SessionModel.created_at.desc().nulls_last())
        .limit(capped)
    )

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        rows = result.scalars().all()

    logger.info(
        "[polaris.post_call.search] tenant=%s returned %d session(s)",
        tenant_name,
        len(rows),
    )
    return [_slim_session_dict(r) for r in rows]


async def get_post_call_session(
    tenant_name: str,
    session_id: str,
) -> Optional[dict[str, Any]]:
    """Return a single tenant-scoped post-call session, or None if not found / wrong tenant."""
    logger.info(
        "[polaris.post_call.get] tenant=%s session_id=%s",
        tenant_name,
        session_id,
    )

    if not session_id:
        return None

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.post_call.get] unknown tenant_name=%r — returning None",
            tenant_name,
        )
        return None

    stmt = (
        select(SessionModel)
        .join(User, User.auth_broker_sub == SessionModel.user_id)
        .join(Role, Role.id == User.role_id)
        .where(
            SessionModel.session_id == session_id,
            User.tenant_id == tenant_uuid,
            User.persona == "tam",
            Role.role_name == "user",
            SessionModel.session_type == "post_call",
            SessionModel.deleted_at_ms.is_(None),
        )
    )

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        row = result.scalars().first()

    if not row:
        logger.info(
            "[polaris.post_call.get] no session found for session_id=%s in tenant=%s",
            session_id,
            tenant_name,
        )
        return None

    logger.debug(
        "[polaris.post_call.get] returning session_id=%s session_type=%s",
        row.session_id,
        row.session_type,
    )
    return _full_session_dict(row)
