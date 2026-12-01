"""Sync-session repository for rep-saved Custom Target Lists.

Mirrors ``user_preferences_repository`` — module-level functions over
``SyncSessionLocal`` returning API-shaped dicts. Scoping by user/tenant is the
caller's (service) responsibility; this layer only persists and reads.
"""

from __future__ import annotations

from typing import Any, Iterable

from sqlalchemy import func

from libs.database.sync_models import RepTargetList
from libs.database.sync_session import SyncSessionLocal


def _lowered(values: Iterable[str]) -> list[str]:
    """Non-empty ids, lowercased and de-duplicated, for case-insensitive match."""
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        if not v:
            continue
        low = str(v).lower()
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def _to_ms(value) -> int | None:
    """Serialize a tz-aware datetime to epoch milliseconds, or None."""
    if value is None:
        return None
    return int(value.timestamp() * 1000)


def _row_to_summary(row: RepTargetList) -> dict[str, Any]:
    """List-view dict (no heavy snapshot payload)."""
    return {
        "id": str(row.id),
        "tenantId": row.tenant_id,
        "userId": row.user_id,
        "name": row.name,
        "hcpCount": row.hcp_count,
        "filterSpec": row.filter_spec,
        "createdAt": _to_ms(row.created_at),
        "updatedAt": _to_ms(row.updated_at),
    }


def _row_to_detail(row: RepTargetList) -> dict[str, Any]:
    """Detail-view dict — includes the frozen snapshot rendered verbatim."""
    detail = _row_to_summary(row)
    detail["snapshot"] = row.snapshot
    return detail


def create(
    *,
    user_id: str,
    tenant_id: str | None,
    name: str,
    filter_spec: dict | None,
    snapshot: dict | None,
    hcp_count: int | None,
) -> dict[str, Any]:
    """Insert a new target list and return its detail dict."""
    db = SyncSessionLocal()
    try:
        row = RepTargetList(
            user_id=user_id,
            tenant_id=tenant_id,
            name=name,
            filter_spec=filter_spec,
            snapshot=snapshot,
            hcp_count=hcp_count,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return _row_to_detail(row)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def list_for_user(
    user_ids: Iterable[str], tenant_id: str | None = None
) -> list[dict[str, Any]]:
    """Return summary dicts for the given user id(s), newest first."""
    ids = _lowered(user_ids)
    if not ids:
        return []
    db = SyncSessionLocal()
    try:
        query = db.query(RepTargetList).filter(
            func.lower(RepTargetList.user_id).in_(ids)
        )
        if tenant_id:
            query = query.filter(
                func.lower(RepTargetList.tenant_id) == tenant_id.lower()
            )
        rows = query.order_by(RepTargetList.created_at.desc()).all()
        return [_row_to_summary(r) for r in rows]
    finally:
        db.close()


def get_by_id(
    list_id: str, user_ids: Iterable[str], tenant_id: str | None = None
) -> dict[str, Any] | None:
    """Return the detail dict for a list owned by one of ``user_ids``, or None."""
    ids = _lowered(user_ids)
    if not list_id or not ids:
        return None
    db = SyncSessionLocal()
    try:
        query = db.query(RepTargetList).filter(
            RepTargetList.id == list_id,
            func.lower(RepTargetList.user_id).in_(ids),
        )
        if tenant_id:
            query = query.filter(
                func.lower(RepTargetList.tenant_id) == tenant_id.lower()
            )
        row = query.first()
        return _row_to_detail(row) if row else None
    finally:
        db.close()


def delete(list_id: str, user_ids: Iterable[str], tenant_id: str | None = None) -> bool:
    """Delete a list owned by one of ``user_ids``. Returns True if a row was removed."""
    ids = _lowered(user_ids)
    if not list_id or not ids:
        return False
    db = SyncSessionLocal()
    try:
        query = db.query(RepTargetList).filter(
            RepTargetList.id == list_id,
            func.lower(RepTargetList.user_id).in_(ids),
        )
        if tenant_id:
            query = query.filter(
                func.lower(RepTargetList.tenant_id) == tenant_id.lower()
            )
        row = query.first()
        if not row:
            return False
        db.delete(row)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
