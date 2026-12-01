"""
User preferences repository: read/write user preferences in PostgreSQL (sync).

Used for dual-write (DynamoDB + PG) and read-from-PG during UserPreferences migration.
Returns API-shaped dicts (camelCase keys) for compatibility with existing call sites.
"""

from __future__ import annotations

from typing import Any

from libs.database.sync_models import UserPreference as UserPreferenceModel
from libs.database.sync_session import SyncSessionLocal


def _row_to_api_dict(row: UserPreferenceModel) -> dict[str, Any]:
    """Map UserPreference model to API-shaped dict (camelCase)."""
    return {
        "userId": row.user_id,
        "createdAt": row.created_at_ms,
        "updatedAt": row.updated_at_ms,
        "notifications": row.notifications,
        "pushNotificationEnabled": row.push_notification_enabled,
    }


def get_by_user_id(user_id: str) -> dict[str, Any] | None:
    """Return user preferences by user_id as API-shaped dict, or None."""
    if not user_id:
        return None
    db = SyncSessionLocal()
    try:
        row = (
            db.query(UserPreferenceModel)
            .filter(UserPreferenceModel.user_id == user_id)
            .first()
        )
        if not row:
            return None
        return _row_to_api_dict(row)
    finally:
        db.close()


def list_users_with_push_enabled(limit: int = 100) -> list[dict[str, Any]]:
    """List user preferences where push_notification_enabled is True (read from PG)."""
    db = SyncSessionLocal()
    try:
        rows = (
            db.query(UserPreferenceModel)
            .filter(UserPreferenceModel.push_notification_enabled.is_(True))
            .limit(limit)
            .all()
        )
        return [_row_to_api_dict(r) for r in rows]
    finally:
        db.close()


def upsert_from_dynamodb_item(item: dict[str, Any]) -> bool:
    """Create or update user preferences in PG from DynamoDB-shaped item. Returns True on success."""
    user_id = (item.get("userId") or "").strip()[:255]
    if not user_id:
        return False

    def _get(key: str, *alts: str) -> Any:
        v = item.get(key)
        for alt in alts:
            if v is not None:
                break
            v = item.get(alt)
        return v

    def _to_int(x: Any) -> int | None:
        if x is None:
            return None
        try:
            return int(x)
        except (TypeError, ValueError):
            return None

    def _to_bool(x: Any) -> bool | None:
        if x is None:
            return None
        if isinstance(x, bool):
            return x
        if isinstance(x, str):
            return x.lower() in ("true", "1", "yes")
        try:
            return bool(x)
        except (TypeError, ValueError):
            return None

    notifications = item.get("notifications")
    if isinstance(notifications, dict):
        pass
    else:
        notifications = None

    created_at_ms = _to_int(_get("createdAt"))
    updated_at_ms = _to_int(_get("updatedAt"))
    push_notification_enabled = _to_bool(_get("pushNotificationEnabled"))

    db = SyncSessionLocal()
    try:
        existing = (
            db.query(UserPreferenceModel)
            .filter(UserPreferenceModel.user_id == user_id)
            .first()
        )
        if existing:
            existing.created_at_ms = created_at_ms
            existing.updated_at_ms = updated_at_ms
            existing.notifications = notifications
            existing.push_notification_enabled = push_notification_enabled
        else:
            db.add(
                UserPreferenceModel(
                    user_id=user_id,
                    created_at_ms=created_at_ms,
                    updated_at_ms=updated_at_ms,
                    notifications=notifications,
                    push_notification_enabled=push_notification_enabled,
                )
            )
        db.commit()
        return True
    except Exception:
        db.rollback()
        return False
    finally:
        db.close()


def upsert(
    user_id: str,
    *,
    created_at_ms: int | None = None,
    updated_at_ms: int | None = None,
    notifications: dict | None = None,
    push_notification_enabled: bool | None = None,
) -> bool:
    """Create or update user preferences by user_id. Returns True on success."""
    if not user_id:
        return False
    db = SyncSessionLocal()
    try:
        existing = (
            db.query(UserPreferenceModel)
            .filter(UserPreferenceModel.user_id == user_id)
            .first()
        )
        if existing:
            if created_at_ms is not None:
                existing.created_at_ms = created_at_ms
            if updated_at_ms is not None:
                existing.updated_at_ms = updated_at_ms
            if notifications is not None:
                existing.notifications = notifications
            if push_notification_enabled is not None:
                existing.push_notification_enabled = push_notification_enabled
        else:
            db.add(
                UserPreferenceModel(
                    user_id=user_id,
                    created_at_ms=created_at_ms,
                    updated_at_ms=updated_at_ms,
                    notifications=notifications,
                    push_notification_enabled=push_notification_enabled,
                )
            )
        db.commit()
        return True
    except Exception:
        db.rollback()
        return False
    finally:
        db.close()
