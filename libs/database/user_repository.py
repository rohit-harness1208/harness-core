"""
User repository: read/update users (ACL) from PostgreSQL.

Sync: get_users_by_persona (used by PersonaCacheService sync path).
Async: ACL lookups/updates and get_users_by_persona_async (used by AclService, auth, PersonaAclService, PersonaCacheService async path).
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import and_, case, func, select

from libs.database.sync_models import Persona, PersonaMapping, Role, Tenant, User
from libs.database.sync_session import AsyncSessionLocal, SyncSessionLocal

logger = logging.getLogger(__name__)


def _apply_datetime_window(
    q,
    column,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
):
    if start_dt is not None:
        q = q.where(column >= start_dt)
    if end_dt is not None:
        q = q.where(column < end_dt)
    return q


def _row_to_acl_entry_dict(
    user: User,
    tenant_name_str: str,
    role_name: str,
    persona_code: str | None,
) -> dict[str, Any]:
    """Build AclEntry-shaped dict from User + tenant + role + mapped persona."""
    return {
        "id": str(user.id),
        "tenant_name": tenant_name_str,
        "email_id": user.email_id or "",
        "role": role_name,
        "status": user.status,
        "app_access_status": user.app_access_status or user.status,
        "provider_user_id": user.provider_user_id,
        "persona": persona_code,
    }


def _persona_mapping_join_condition():
    return and_(
        PersonaMapping.tenant_id == User.tenant_id,
        PersonaMapping.user_id == User.id,
    )


def _outerjoin_persona(q):
    return q.outerjoin(
        PersonaMapping,
        _persona_mapping_join_condition(),
    ).outerjoin(Persona, Persona.id == PersonaMapping.persona_id)


def _filter_by_persona(q, persona: str):
    return (
        q.join(
            PersonaMapping,
            _persona_mapping_join_condition(),
        )
        .join(Persona, Persona.id == PersonaMapping.persona_id)
        .where(func.lower(Persona.persona_code) == persona.lower())
    )


def get_users_by_persona(
    tenant_id_str: str,
    persona: str,
    status: str = "active",
) -> list[dict[str, Any]]:
    """
    Return list of user dicts for tenant + persona (and optional status).
    Dict keys: provider_user_id, email_id, role, status, tenant_name, persona,
    first_name, last_name (for cache/compat and processor notifications).
    """
    session = SyncSessionLocal()
    try:
        q = (
            select(User, Tenant.tenant_name, Role.role_name, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(Tenant.tenant_name == tenant_id_str)
        )
        q = _filter_by_persona(q, persona)
        if status:
            q = q.where(User.status == status)
        result = session.execute(q)
        rows = result.all()
        return [
            {
                "provider_user_id": user.provider_user_id,
                "email_id": user.email_id,
                "role": role_name,
                "status": user.status,
                "tenant_name": tenant_name_str,
                "persona": persona_code,
                "first_name": user.first_name,
                "last_name": user.last_name,
            }
            for user, tenant_name_str, role_name, persona_code in rows
        ]
    finally:
        session.close()


# ---------- Async (ACL/auth and persona cache on login) ----------


def get_acl_entry_by_provider_user_id(
    provider_user_id: str,
) -> dict[str, Any] | None:
    """Sync: return ACL entry by provider_user_id (case-insensitive). Prefer active status."""
    if not provider_user_id:
        return None
    session = SyncSessionLocal()
    try:
        q = (
            select(User, Tenant.tenant_name, Role.role_name, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(func.lower(User.provider_user_id) == func.lower(provider_user_id))
        )
        q = _outerjoin_persona(q)
        result = session.execute(q)
        rows = result.all()
        if not rows:
            return None
        for row in rows:
            if row[0].status == "active":
                return _row_to_acl_entry_dict(row[0], row[1], row[2], row[3])
        return _row_to_acl_entry_dict(rows[0][0], rows[0][1], rows[0][2], rows[0][3])
    finally:
        session.close()


def get_sub_tas_by_provider_user_id(
    provider_user_id: str,
    tenant_id_str: str = "",
) -> list[str] | None:
    """Return a rep's mapped sub-therapeutic-areas (persona_mapping.sub_tas, e.g.
    ["lung"]) — a acme-side rep attribute, not a CRM field, so this is the only
    place it's resolvable from. Used to TA-gate form fields (see
    conditional_fields.is_ta_gated_field_enabled), the same way persona itself is
    resolved by provider_user_id above. None if the rep has no mapping row, or if
    the lookup itself fails — best-effort, never blocks the caller (mirrors
    lookup_session_extract's shape)."""
    if not provider_user_id:
        return None
    if not tenant_id_str:
        tenant_id_str = os.getenv("TENANT_NAME", "")
    if not tenant_id_str:
        return None

    session = SyncSessionLocal()
    try:
        q = (
            select(PersonaMapping.sub_tas)
            .join(User, PersonaMapping.user_id == User.id)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_id_str)
            .where(func.lower(User.provider_user_id) == func.lower(provider_user_id))
        )
        row = session.execute(q).first()
        return list(row[0]) if row and row[0] else None
    except Exception as e:
        logger.warning(
            "[get_sub_tas_by_provider_user_id] failed for %s: %s", provider_user_id, e
        )
        return None
    finally:
        session.close()


def get_persona_by_provider_user_id(
    provider_user_id: str,
    tenant_id_str: str = "",
) -> str | None:
    """Return a user's mapped persona code, falling back to users.persona."""
    if not provider_user_id:
        return None
    if not tenant_id_str:
        tenant_id_str = os.getenv("TENANT_NAME", "")
    if not tenant_id_str:
        return None

    session = SyncSessionLocal()
    try:
        q = (
            select(User.persona, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_id_str)
            .where(func.lower(User.provider_user_id) == func.lower(provider_user_id))
        )
        q = _outerjoin_persona(q)
        result = session.execute(q)
        rows = result.all()
        if not rows:
            return None

        for user_persona, mapped_persona in rows:
            persona = mapped_persona or user_persona
            if persona:
                return persona.strip().lower()
        return None
    finally:
        session.close()


async def get_acl_entry_by_provider_user_id_async(
    provider_user_id: str,
) -> dict[str, Any] | None:
    """Async: return ACL entry by provider_user_id (case-insensitive). Prefer active status."""
    if not provider_user_id:
        return None
    async with AsyncSessionLocal() as session:
        q = (
            select(User, Tenant.tenant_name, Role.role_name, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(func.lower(User.provider_user_id) == func.lower(provider_user_id))
        )
        q = _outerjoin_persona(q)
        result = await session.execute(q)
        rows = result.all()
        if not rows:
            return None
        for row in rows:
            if row[0].status == "active":
                return _row_to_acl_entry_dict(row[0], row[1], row[2], row[3])
        return _row_to_acl_entry_dict(rows[0][0], rows[0][1], rows[0][2], rows[0][3])


async def get_auth_broker_sub_by_provider_user_id(
    provider_user_id: str,
) -> str | None:
    """Async: resolve a rep's ``auth_broker_sub`` (Cognito sub / AAD OID) from
    their ``provider_user_id`` (login handle), case-insensitive.

    Returns ``None`` if the handle is unknown or the rep has no sub yet (never
    logged in) — activity is keyed on ``auth_broker_sub``, so a rep with no sub
    has no attributable usage. Prefers an ``active`` row.
    """
    if not provider_user_id:
        return None
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(User.auth_broker_sub, User.status).where(
                func.lower(User.provider_user_id) == func.lower(provider_user_id)
            )
        )
        rows = [(sub, status) for sub, status in result.all() if sub]
        if not rows:
            return None
        for sub, status in rows:
            if status == "active":
                return sub
        return rows[0][0]


async def get_user_by_sub_async(sub: str) -> dict[str, Any] | None:
    """Async: look up ACL entry by auth_broker_sub (Cognito sub or AAD OID).

    Falls back to primary-key UUID lookup so that callers passing the DB `id`
    (e.g. the VAPI path where ``user.id`` is used as user_id) also resolve.
    """
    if not sub:
        return None

    async with AsyncSessionLocal() as session:
        # 1. Try auth_broker_sub match (works for Cognito sub / AAD OID)
        q = (
            select(User, Tenant.tenant_name, Role.role_name)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(User.auth_broker_sub == sub)
        )
        result = await session.execute(q)
        rows = result.all()
        if rows:
            for row in rows:
                if row[0].status == "active":
                    return _row_to_acl_entry_dict(row[0], row[1], row[2], None)
            return _row_to_acl_entry_dict(rows[0][0], rows[0][1], rows[0][2], None)

        # 2. Fallback: treat sub as DB primary-key UUID
        try:
            uid = uuid.UUID(sub)
        except (ValueError, TypeError):
            return None

        q2 = (
            select(User, Tenant.tenant_name, Role.role_name)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(User.id == uid)
        )
        result2 = await session.execute(q2)
        rows2 = result2.all()
        if not rows2:
            return None
        for row in rows2:
            if row[0].status == "active":
                return _row_to_acl_entry_dict(row[0], row[1], row[2], None)
        return _row_to_acl_entry_dict(rows2[0][0], rows2[0][1], rows2[0][2], None)


async def get_acl_entry_by_email_async(email: str) -> dict[str, Any] | None:
    """Async: return ACL entry by email_id (case-insensitive). Prefer active status."""
    if not email:
        return None
    email_lower = email.strip().lower()
    async with AsyncSessionLocal() as session:
        q = (
            select(User, Tenant.tenant_name, Role.role_name, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(func.lower(User.email_id) == email_lower)
        )
        q = _outerjoin_persona(q)
        result = await session.execute(q)
        rows = result.all()
        if not rows:
            return None
        for row in rows:
            if row[0].status == "active":
                return _row_to_acl_entry_dict(row[0], row[1], row[2], row[3])
        return _row_to_acl_entry_dict(rows[0][0], rows[0][1], rows[0][2], rows[0][3])


async def get_role_by_email_async(email: str) -> str | None:
    """Async: return role name for email, or None. Prefer active status."""
    entry = await get_acl_entry_by_email_async(email)
    return entry.get("role") if entry else None


def update_on_login(
    user_id: str,
    app_access_status: str,
    provider_user_id: str | None = None,
    auth_broker_provider: str | None = None,
    auth_broker_sub: str | None = None,
    email_id: str | None = None,
) -> bool:
    """
    Update app_access_status (and optionally identity fields) on successful login.
    Called after ACL lookup so the User table stays in sync with resolved identity.
    """
    import uuid

    session = SyncSessionLocal()
    try:
        try:
            uid = uuid.UUID(user_id)
        except (ValueError, TypeError):
            return False
        user = session.get(User, uid)
        if not user:
            return False
        normalized_email = (
            email_id.strip().lower() if email_id and email_id.strip() else None
        )
        current_email = (
            user.email_id.strip().lower()
            if user.email_id and user.email_id.strip()
            else None
        )
        user.app_access_status = app_access_status
        if provider_user_id:
            user.provider_user_id = provider_user_id
        if auth_broker_provider:
            user.auth_broker_provider = auth_broker_provider
        if auth_broker_sub:
            user.auth_broker_sub = auth_broker_sub
        if normalized_email and not current_email:
            email_conflict = session.execute(
                select(User.id)
                .where(func.lower(User.email_id) == normalized_email)
                .where(User.id != user.id)
            ).first()
            if not email_conflict:
                user.email_id = normalized_email
            else:
                logger.warning(
                    "Skipping login email backfill for user_id=%s because email_id=%s already exists on another user",
                    user_id,
                    normalized_email,
                )
        elif (
            normalized_email
            and current_email == normalized_email
            and user.email_id != normalized_email
        ):
            user.email_id = normalized_email
        session.commit()
        return True
    except Exception:
        session.rollback()
        return False
    finally:
        session.close()


async def update_status_async(user_id: str, status: str) -> bool:
    """Async: update user status by id (UUID string). Returns True on success."""
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        return False
    async with AsyncSessionLocal() as session:
        try:
            user = await session.get(User, uid)
            if not user:
                return False
            user.status = status
            await session.commit()
            return True
        except Exception:
            await session.rollback()
            return False


async def get_tenant_and_role(
    tenant_name: str, role_name: str
) -> tuple[uuid.UUID, uuid.UUID] | None:
    """Return (tenant_id, role_id) for tenant_name + role_name, or None."""
    async with AsyncSessionLocal() as session:
        t_result = await session.execute(
            select(Tenant.id).where(Tenant.tenant_name == tenant_name)
        )
        tenant_row = t_result.scalar_one_or_none()
        if tenant_row is None:
            return None
        tenant_id = tenant_row

        r_result = await session.execute(
            select(Role.id).where(
                Role.tenant_id == tenant_id, Role.role_name == role_name
            )
        )
        role_id = r_result.scalar_one_or_none()
        if role_id is None:
            return None
        return (tenant_id, role_id)


async def create_user_if_not_exists(
    tenant_id: uuid.UUID,
    role_id: uuid.UUID,
    provider_user_id: str,
    email: str,
    first_name: str | None = None,
    last_name: str | None = None,
) -> dict[str, Any] | None:
    """Auto-provision a user row. If email already exists, return existing ACL-entry dict."""
    async with AsyncSessionLocal() as session:
        try:
            if email:
                existing = await session.execute(
                    select(User, Tenant.tenant_name, Role.role_name)
                    .join(Tenant, User.tenant_id == Tenant.id)
                    .join(Role, User.role_id == Role.id)
                    .where(func.lower(User.email_id) == email.strip().lower())
                )
                row = existing.first()
                if row:
                    return _row_to_acl_entry_dict(row[0], row[1], row[2], None)

            new_user = User(
                id=uuid.uuid4(),
                tenant_id=tenant_id,
                role_id=role_id,
                provider_user_id=provider_user_id,
                email_id=email.strip().lower() if email else None,
                first_name=first_name,
                last_name=last_name,
                status="active",
                app_access_status="active",
                auth_broker_provider="aad",
            )
            session.add(new_user)
            await session.commit()

            refreshed = await session.execute(
                select(User, Tenant.tenant_name, Role.role_name)
                .join(Tenant, User.tenant_id == Tenant.id)
                .join(Role, User.role_id == Role.id)
                .where(User.id == new_user.id)
            )
            r = refreshed.first()
            if r:
                return _row_to_acl_entry_dict(r[0], r[1], r[2], None)
            return None
        except Exception:
            await session.rollback()
            return None


async def update_user_role_async(user_id: str, new_role_id: uuid.UUID) -> bool:
    """Update a user's role_id FK. Returns True on success."""
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        return False
    async with AsyncSessionLocal() as session:
        try:
            user = await session.get(User, uid)
            if not user:
                return False
            user.role_id = new_role_id
            await session.commit()
            return True
        except Exception:
            await session.rollback()
            return False


async def deactivate_user_async(user_id: str) -> bool:
    """Set status=inactive, app_access_status=revoked (lazy revocation)."""
    try:
        uid = uuid.UUID(user_id)
    except (ValueError, TypeError):
        return False
    async with AsyncSessionLocal() as session:
        try:
            user = await session.get(User, uid)
            if not user:
                return False
            user.status = "inactive"
            user.app_access_status = "revoked"
            await session.commit()
            return True
        except Exception:
            await session.rollback()
            return False


async def get_active_users_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
    include_session_count: bool = False,
) -> list:
    """Async: return active users with the given persona who have non-deleted sessions.

    Args:
        tenant_name: Tenant name to scope the query.
        cognito_subs: Set of Cognito user subs to filter sessions by.
            Only sessions with user_id matching a known Cognito sub are counted.
        persona: User persona filter (default 'tam').
        start_dt: Inclusive lower bound for session creation time.
        end_dt: Exclusive upper bound for session creation time.
        include_session_count: If True, return session_count per user ordered desc.
            If False, return distinct users.
    """
    from libs.database.sync_models import Run
    from libs.database.sync_models import Session as SessionModel

    columns = [User.provider_user_id, User.email_id, Tenant.tenant_name]
    if include_session_count:
        columns.append(
            func.count(func.distinct(SessionModel.session_id)).label("session_count")
        )

    q = (
        select(*columns)
        .join(Tenant, User.tenant_id == Tenant.id)
        .join(SessionModel, SessionModel.user_id == User.auth_broker_sub)
    )

    if include_session_count:
        q = q.join(Run, Run.session_id == SessionModel.session_id)

    q = q.where(Tenant.tenant_name == tenant_name)
    q = _filter_by_persona(q, persona)
    q = q.where(SessionModel.deleted_at_ms == None)
    q = q.where(SessionModel.user_id.in_(cognito_subs))

    q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

    if include_session_count:
        q = q.group_by(User.provider_user_id, User.email_id, Tenant.tenant_name)
        q = q.order_by(func.count(func.distinct(SessionModel.session_id)).desc())
    else:
        q = q.distinct()

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        rows = result.all()

        # [DEBUG] Run unfiltered count to compare
        q_debug = (
            select(func.count(func.distinct(User.id)))
            .select_from(SessionModel)
            .join(User, SessionModel.user_id == User.auth_broker_sub)
            .join(Tenant, User.tenant_id == Tenant.id)
            .where(Tenant.tenant_name == tenant_name)
            .where(SessionModel.deleted_at_ms == None)
        )
        q_debug = _filter_by_persona(q_debug, persona)
        q_debug = _apply_datetime_window(
            q_debug,
            SessionModel.created_at,
            start_dt,
            end_dt,
        )
        debug_result = await session.execute(q_debug)
        unfiltered_count = debug_result.scalar()
        logger.info(
            f"[DEBUG] get_active_users_async: cognito_subs={len(cognito_subs)}, "
            f"start_dt={start_dt}, end_dt={end_dt}, "
            f"unfiltered_user_count={unfiltered_count}, filtered_rows={len(rows)}"
        )

        return rows


async def get_post_call_usage_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Async: return TAMs with post-call sessions in the selected date range.

    Returns post_call_count and active_post_call_days per user, sorted by
    post_call_count descending. Only users with at least one post-call session
    are included.
    """
    from libs.database.sync_models import Session as SessionModel

    post_call_stats = (
        select(
            SessionModel.user_id.label("auth_broker_sub"),
            func.count(func.distinct(SessionModel.session_id)).label("post_call_count"),
            func.count(func.distinct(func.date(SessionModel.created_at))).label(
                "active_post_call_days"
            ),
        )
        .where(SessionModel.user_id.in_(cognito_subs))
        .where(SessionModel.session_type == "post_call")
        .where(SessionModel.deleted_at_ms == None)
    )
    post_call_stats = _apply_datetime_window(
        post_call_stats,
        SessionModel.created_at,
        start_dt,
        end_dt,
    )
    post_call_stats = post_call_stats.group_by(SessionModel.user_id).subquery()

    q = (
        select(
            User.provider_user_id,
            User.email_id,
            Tenant.tenant_name,
            post_call_stats.c.post_call_count,
            post_call_stats.c.active_post_call_days,
        )
        .join(Tenant, User.tenant_id == Tenant.id)
        .join(
            post_call_stats,
            post_call_stats.c.auth_broker_sub == User.auth_broker_sub,
        )
        .where(Tenant.tenant_name == tenant_name)
        .order_by(post_call_stats.c.post_call_count.desc())
    )
    q = _filter_by_persona(q, persona)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_users_by_weekly_usage_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
) -> list:
    """Async: return all users with their distinct active session days in the last 7 days.

    Uses a LEFT JOIN so users with zero sessions get active_days = 0.
    """
    from datetime import datetime, timedelta, timezone

    from libs.database.sync_models import Session as SessionModel

    cutoff = datetime.now(timezone.utc) - timedelta(days=7)

    session_days = (
        select(
            SessionModel.user_id.label("auth_broker_sub"),
            func.count(func.distinct(func.date(SessionModel.created_at))).label(
                "active_days"
            ),
            func.count(SessionModel.session_id).label("session_count"),
        )
        .where(SessionModel.created_at >= cutoff)
        .where(SessionModel.user_id.in_(cognito_subs))
        .group_by(SessionModel.user_id)
        .subquery()
    )

    q = (
        select(
            User.provider_user_id,
            User.email_id,
            Tenant.tenant_name,
            func.coalesce(session_days.c.active_days, 0).label("active_days"),
            func.coalesce(session_days.c.session_count, 0).label("session_count"),
        )
        .join(Tenant, User.tenant_id == Tenant.id)
        .outerjoin(session_days, session_days.c.auth_broker_sub == User.auth_broker_sub)
        .where(Tenant.tenant_name == tenant_name)
    )
    q = _filter_by_persona(q, persona)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_pre_call_usage_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Async: return TAMs with pre-call sessions (text/voice) in the selected date range.

    Returns pre_call_count and active_pre_call_days per user, sorted by
    pre_call_count descending. Only users with at least one pre-call session
    are included.
    """
    from libs.database.sync_models import Session as SessionModel

    pre_call_stats = (
        select(
            SessionModel.user_id.label("auth_broker_sub"),
            func.count(func.distinct(SessionModel.session_id)).label("pre_call_count"),
            func.count(func.distinct(func.date(SessionModel.created_at))).label(
                "active_pre_call_days"
            ),
        )
        .where(SessionModel.user_id.in_(cognito_subs))
        .where(SessionModel.session_type.in_(["text", "voice"]))
        .where(SessionModel.deleted_at_ms == None)
    )
    pre_call_stats = _apply_datetime_window(
        pre_call_stats,
        SessionModel.created_at,
        start_dt,
        end_dt,
    )
    pre_call_stats = pre_call_stats.group_by(SessionModel.user_id).subquery()

    q = (
        select(
            User.provider_user_id,
            User.email_id,
            Tenant.tenant_name,
            pre_call_stats.c.pre_call_count,
            pre_call_stats.c.active_pre_call_days,
        )
        .join(Tenant, User.tenant_id == Tenant.id)
        .join(
            pre_call_stats,
            pre_call_stats.c.auth_broker_sub == User.auth_broker_sub,
        )
        .where(Tenant.tenant_name == tenant_name)
        .order_by(pre_call_stats.c.pre_call_count.desc())
    )
    q = _filter_by_persona(q, persona)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_never_logged_in_users_async(
    tenant_name: str,
    persona: str = "tam",
    cognito_subs: set[str] | None = None,
) -> list:
    """Async: return users with the given persona who have zero matching sessions.

    When cognito_subs is provided, matches the rest of the analytics dashboard
    by only considering auth-backed sessions whose user_id is in that cohort.
    Otherwise, falls back to provider_user_id matching for legacy callers.
    """
    from libs.database.sync_models import Session as SessionModel

    session_join_condition = SessionModel.provider_user_id == User.provider_user_id
    if cognito_subs is not None:
        session_join_condition = and_(
            SessionModel.user_id == User.auth_broker_sub,
            SessionModel.user_id.in_(cognito_subs),
        )

    q = (
        select(User.provider_user_id, User.email_id, Tenant.tenant_name)
        .join(Tenant, User.tenant_id == Tenant.id)
        .outerjoin(SessionModel, session_join_condition)
        .where(Tenant.tenant_name == tenant_name)
        .where(SessionModel.session_id == None)
    )
    q = _filter_by_persona(q, persona)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_crm_drafted_sessions_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Async: return post-call sessions with CRM logging status drafted/submitted.

    Returns rows with: session_id, provider_user_id, tenant_name,
    post_call_crm_logging_status for the selected date range. Only sessions
    whose Cognito user_id matches a known tenant TAM are included.
    """
    from libs.database.sync_models import Session as SessionModel

    q = (
        select(
            SessionModel.session_id,
            User.provider_user_id,
            Tenant.tenant_name,
            SessionModel.post_call_crm_logging_status,
        )
        .join(Tenant, User.tenant_id == Tenant.id)
        .join(
            SessionModel,
            SessionModel.user_id == User.auth_broker_sub,
        )
        .where(Tenant.tenant_name == tenant_name)
        .where(SessionModel.user_id.in_(cognito_subs))
        .where(SessionModel.session_type == "post_call")
        .where(SessionModel.post_call_crm_logging_status.in_(["drafted", "submitted"]))
        .where(SessionModel.deleted_at_ms == None)
    )
    q = _filter_by_persona(q, persona)
    q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_avg_daily_active_users_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Async: return per-day distinct user counts for the selected date range.

    Returns rows of (session_date, user_count) for days that had activity.
    The service layer computes the average across the full selected range.
    """
    from libs.database.sync_models import Session as SessionModel

    q = (
        select(
            func.date(SessionModel.created_at).label("session_date"),
            func.count(func.distinct(User.id)).label("user_count"),
        )
        .join(User, SessionModel.user_id == User.auth_broker_sub)
        .join(Tenant, User.tenant_id == Tenant.id)
        .where(Tenant.tenant_name == tenant_name)
        .where(SessionModel.deleted_at_ms == None)
        .where(SessionModel.user_id.in_(cognito_subs))
        .group_by(func.date(SessionModel.created_at))
    )
    q = _filter_by_persona(q, persona)
    q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_users_with_runs_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Async: return distinct TAM user_ids who have runs in the selected date range.

    Joins runs → users → tenants to scope by tenant and persona. Only sessions
    whose Cognito user_id matches a known tenant TAM are included.
    """
    from libs.database.sync_models import Run
    from libs.database.sync_models import Session as SessionModel

    q = (
        select(User.provider_user_id)
        .join(Tenant, User.tenant_id == Tenant.id)
        .join(SessionModel, SessionModel.user_id == User.auth_broker_sub)
        .join(Run, Run.session_id == SessionModel.session_id)
        .where(Tenant.tenant_name == tenant_name)
        .where(SessionModel.user_id.in_(cognito_subs))
        .distinct()
    )
    q = _filter_by_persona(q, persona)
    q = _apply_datetime_window(q, Run.created_at, start_dt, end_dt)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_users_by_persona_async(
    tenant_id_str: str,
    persona: str,
    status: str = "active",
) -> list[dict[str, Any]]:
    """Async: list of user dicts for tenant + persona, including name fields."""
    async with AsyncSessionLocal() as session:
        q = (
            select(User, Tenant.tenant_name, Role.role_name, Persona.persona_code)
            .join(Tenant, User.tenant_id == Tenant.id)
            .join(Role, User.role_id == Role.id)
            .where(Tenant.tenant_name == tenant_id_str)
        )
        q = _filter_by_persona(q, persona)
        if status:
            q = q.where(User.status == status)
        result = await session.execute(q)
        rows = result.all()
        return [
            {
                "provider_user_id": user.provider_user_id,
                "email_id": user.email_id,
                "role": role_name,
                "status": user.status,
                "tenant_name": tenant_name_str,
                "persona": persona_code,
                "first_name": user.first_name,
                "last_name": user.last_name,
            }
            for user, tenant_name_str, role_name, persona_code in rows
        ]


async def get_user_metrics_aggregated_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Single aggregation query returning one row per user with all metrics.

    Columns returned per row:
        provider_user_id, email_id, tenant_name,
        total_session_count     – distinct non-deleted sessions all-time
        range_session_count     – non-deleted sessions in [start_dt, end_dt)
        pre_call_count          – distinct non-deleted text/voice sessions in range
        active_pre_call_days    – distinct days with pre-call sessions
        post_call_count         – distinct non-deleted post_call sessions in range
        active_post_call_days   – distinct days with post-call sessions
        crm_vai_count           – distinct non-deleted drafted/submitted post_call
        has_runs_in_range       – 1 if user has any run in range, else 0
    """
    from libs.database.sync_models import Run
    from libs.database.sync_models import Session as SessionModel

    date_in_range = (
        and_(
            SessionModel.created_at >= start_dt,
            SessionModel.created_at < end_dt,
        )
        if start_dt is not None and end_dt is not None
        else None
    )

    run_in_range = (
        and_(
            Run.created_at >= start_dt,
            Run.created_at < end_dt,
        )
        if start_dt is not None and end_dt is not None
        else None
    )

    columns = [
        User.provider_user_id,
        User.email_id,
        Tenant.tenant_name,
        func.count(
            func.distinct(
                case(
                    (
                        SessionModel.deleted_at_ms == None,
                        SessionModel.session_id,
                    ),
                )
            )
        ).label("total_session_count"),
    ]

    if date_in_range is not None:
        columns.extend(
            [
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(date_in_range, SessionModel.deleted_at_ms == None),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("range_session_count"),
                # Distinct non-deleted sessions — the outerjoin to runs must
                # not inflate usage counts when a session has multiple runs.
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    date_in_range,
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type.in_(["text", "voice"]),
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("pre_call_count"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    date_in_range,
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type.in_(["text", "voice"]),
                                ),
                                func.date(SessionModel.created_at),
                            ),
                        )
                    )
                ).label("active_pre_call_days"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    date_in_range,
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("post_call_count"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    date_in_range,
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                ),
                                func.date(SessionModel.created_at),
                            ),
                        )
                    )
                ).label("active_post_call_days"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    date_in_range,
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                    SessionModel.post_call_crm_logging_status.in_(
                                        ["drafted", "submitted"]
                                    ),
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("crm_vai_count"),
            ]
        )
    else:
        columns.extend(
            [
                func.count(
                    func.distinct(
                        case(
                            (
                                SessionModel.deleted_at_ms == None,
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("range_session_count"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type.in_(["text", "voice"]),
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("pre_call_count"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type.in_(["text", "voice"]),
                                ),
                                func.date(SessionModel.created_at),
                            ),
                        )
                    )
                ).label("active_pre_call_days"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("post_call_count"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                ),
                                func.date(SessionModel.created_at),
                            ),
                        )
                    )
                ).label("active_post_call_days"),
                func.count(
                    func.distinct(
                        case(
                            (
                                and_(
                                    SessionModel.deleted_at_ms == None,
                                    SessionModel.session_type == "post_call",
                                    SessionModel.post_call_crm_logging_status.in_(
                                        ["drafted", "submitted"]
                                    ),
                                ),
                                SessionModel.session_id,
                            ),
                        )
                    )
                ).label("crm_vai_count"),
            ]
        )

    if run_in_range is not None:
        columns.append(
            func.max(case((run_in_range, 1), else_=0)).label("has_runs_in_range")
        )
    else:
        columns.append(
            func.max(case((Run.created_at != None, 1), else_=0)).label(
                "has_runs_in_range"
            )
        )

    q = (
        select(*columns)
        .join(Tenant, User.tenant_id == Tenant.id)
        .outerjoin(
            SessionModel,
            and_(
                SessionModel.user_id == User.auth_broker_sub,
                SessionModel.user_id.in_(cognito_subs),
            ),
        )
        .outerjoin(Run, Run.session_id == SessionModel.session_id)
        .where(Tenant.tenant_name == tenant_name)
    )
    q = _filter_by_persona(q, persona)
    q = q.group_by(User.provider_user_id, User.email_id, Tenant.tenant_name)

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()


async def get_daily_active_users_async(
    tenant_name: str,
    cognito_subs: set[str],
    persona: str = "tam",
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
) -> list:
    """Per-day distinct user count for avg DAU calculation."""
    from libs.database.sync_models import Session as SessionModel

    q = (
        select(
            func.date(SessionModel.created_at).label("session_date"),
            func.count(func.distinct(User.id)).label("user_count"),
        )
        .select_from(SessionModel)
        .join(User, SessionModel.user_id == User.auth_broker_sub)
        .join(Tenant, User.tenant_id == Tenant.id)
        .where(Tenant.tenant_name == tenant_name)
        .where(SessionModel.deleted_at_ms == None)
        .where(SessionModel.user_id.in_(cognito_subs))
    )
    q = _filter_by_persona(q, persona)
    q = _apply_datetime_window(q, SessionModel.created_at, start_dt, end_dt)
    q = q.group_by(func.date(SessionModel.created_at))

    async with AsyncSessionLocal() as session:
        result = await session.execute(q)
        return result.all()
