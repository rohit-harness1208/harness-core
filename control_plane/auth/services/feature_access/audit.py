"""Audit feed (``user_management_audit_trail``), newest first, cursor paged.

Copied from ``feature_access/services/audit_service.py``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from control_plane.auth.services.feature_access.common import (
    FeatureAccessServiceBase,
    decode_cursor,
    encode_cursor,
    iso,
)


class AuditService(FeatureAccessServiceBase):
    async def audit(
        self,
        tenant: str,
        *,
        feature_key: Optional[str],
        group_id: Optional[str],
        actor: Optional[str],
        from_dt: Optional[datetime],
        to_dt: Optional[datetime],
        cursor: Optional[str],
        limit: int,
    ) -> tuple[list[dict], Optional[str]]:
        after = decode_cursor(cursor) if cursor else None
        async with self.repo.transaction() as s:
            tenant_uuid = await self.repo.tenant_uuid(s, tenant)
            if tenant_uuid is None:
                return [], None
            rows = await self.repo.page_audit(
                s,
                tenant_uuid,
                feature_key=feature_key,
                group_id=group_id,
                actor=actor,
                from_dt=from_dt,
                to_dt=to_dt,
                after=after,
                limit=limit,
            )
        has_more = len(rows) > limit
        rows = rows[:limit]
        items = []
        for r in rows:
            d = r.details or {}
            items.append(
                {
                    "id": str(r.id),
                    "entity_type": d.get("entity_type"),
                    "entity_id": d.get("entity_id"),
                    "entity_label": d.get("entity_label"),
                    "action": (r.action or "").lower(),
                    "actor": d.get("actor") or r.actor_user_id,
                    "summary": d.get("summary"),
                    "before": d.get("before"),
                    "after": d.get("after"),
                    "created_at": iso(r.created_at),
                }
            )
        next_cursor = (
            encode_cursor(rows[-1].created_at, rows[-1].id) if has_more else None
        )
        return items, next_cursor
