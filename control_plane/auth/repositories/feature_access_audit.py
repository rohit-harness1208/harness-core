"""Feature access audit entries in the shared ``user_management_audit_trail``.

Mapping (no new columns): ``event_type`` =
``FEATURE_ACCESS_<FEATURE|GROUP>_<CREATE|UPDATE|DELETE>``, ``action`` =
CREATE/UPDATE/DELETE, ``actor_user_id`` = actor's auth sub, ``actor_role``,
``actor_ip``; the rest in ``details``: ``entity_type``, ``entity_id``,
``entity_label``, ``feature_key`` (feature rows only), ``actor`` (email),
``summary``, ``before``, ``after``.

Copied from ``libs/database/feature_access_audit_repository.py``; the audit
record builder is auth's copy (``audit_trail.build_audit_record``).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import func, or_, select, text, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.repositories.audit_trail import build_audit_record
from control_plane.database.models.auth import UserManagementAuditTrail

AUDIT_EVENT_PREFIX = "FEATURE_ACCESS_"
# Literal (not a bind parameter) so the planner can match the partial index
# ``ix_um_audit_feature_access_feed``, whose predicate is this exact text.
AUDIT_EVENT_PREDICATE = text(
    "user_management_audit_trail.event_type LIKE 'FEATURE_ACCESS_%'"
)

# Who counts as a user for evaluation / "who gets it" / search. Same pair the
# ACL middleware lets in (``app_access_status`` active|invited).


class FeatureAccessAuditQueries:
    async def add_audit(
        self,
        s: AsyncSession,
        *,
        tenant_uuid: uuid.UUID,
        entity_type: str,
        action: str,
        actor_sub: str,
        actor_email: str,
        actor_role: str,
        actor_ip: Optional[str],
        details: dict[str, Any],
    ) -> None:
        s.add(
            build_audit_record(
                tenant_id=tenant_uuid,
                event_type=f"{AUDIT_EVENT_PREFIX}{entity_type.upper()}_{action.upper()}",
                action=action.upper(),
                actor_user_id=actor_sub or actor_email,
                actor_role=actor_role or "",
                actor_ip=actor_ip,
                details={**details, "entity_type": entity_type, "actor": actor_email},
            )
        )
        await s.flush()

    async def page_audit(
        self,
        s: AsyncSession,
        tenant_uuid: uuid.UUID,
        *,
        feature_key: Optional[str] = None,
        group_id: Optional[str] = None,
        actor: Optional[str] = None,
        from_dt: Optional[datetime] = None,
        to_dt: Optional[datetime] = None,
        after: Optional[tuple[datetime, uuid.UUID]] = None,
        limit: int = 50,
    ) -> list[UserManagementAuditTrail]:
        """Newest first, keyset-paged on (created_at, id); fetch ``limit`` +1
        to learn whether another page exists."""
        t = UserManagementAuditTrail
        details = t.details
        q = select(t).where(t.tenant_id == tenant_uuid, AUDIT_EVENT_PREDICATE)
        if feature_key:
            q = q.where(details["feature_key"].astext == feature_key)
        if group_id:
            q = q.where(
                details["entity_type"].astext == "group",
                details["entity_id"].astext == group_id,
            )
        if actor:
            q = q.where(
                or_(
                    func.lower(details["actor"].astext) == actor.lower(),
                    t.actor_user_id == actor,
                )
            )
        if from_dt is not None:
            q = q.where(t.created_at >= from_dt)
        if to_dt is not None:
            q = q.where(t.created_at < to_dt)
        if after is not None:
            q = q.where(tuple_(t.created_at, t.id) < tuple_(after[0], after[1]))
        q = q.order_by(t.created_at.desc(), t.id.desc()).limit(limit + 1)
        return list((await s.execute(q)).scalars())
