"""Read and write ``notifications`` rows (PostgreSQL, sync).

Copied from ``libs/database/notification_repository.py``. Each method gives the
same answer as the old function of the same name (``NotificationRecord``s, the
same dict shapes).

Changes: functions became methods of ``NotificationRepository``, which is given
the caller's ``Session``. Writes run in a savepoint and never commit; the
caller's ``transaction()`` commits (a failed write rolls back only the savepoint
and raises, as the old rollback + raise did). The model comes from
``control_plane.database.models.notifications``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from libs.data_models.notification.notification_table_models import (
    NotificationRecord,
    NotificationStatus,
)
from sqlalchemy.orm import Session

from control_plane.database.models.notifications import (
    Notification as NotificationModel,
)


def _row_to_record(row: NotificationModel) -> NotificationRecord:
    """Map PG row to NotificationRecord."""
    return NotificationRecord(
        notification_id=row.notification_id,
        user_id=row.user_id,
        sent_by=row.sent_by,
        status=row.status or NotificationStatus.QUEUED.value,
        queued_at=row.queued_at or 0,
        created_at=row.created_at_sec or 0,
        updated_at=row.updated_at_sec or 0,
        last_status_updated_at=row.last_status_updated_at or 0,
        channels=row.channels or [],
        save=row.save or False,
        is_read=row.is_read or False,
        content=row.content or {},
        rendered_content=row.rendered_content or {},
        entity_type=row.entity_type or "notification",
        event_id=row.event_id,
        template_id=row.template_id,
        error_message=row.error_message,
        retry_count=row.retry_count or 0,
        delivery_attempts=row.delivery_attempts or [],
    )


class NotificationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(self, record: NotificationRecord) -> NotificationRecord:
        """Insert a notification and return the record. Raises on failure."""
        db = self._session
        with db.begin_nested():
            row = NotificationModel(
                notification_id=record.notification_id,
                user_id=record.user_id,
                sent_by=record.sent_by,
                status=record.status,
                queued_at=record.queued_at,
                created_at_sec=record.created_at,
                updated_at_sec=record.updated_at,
                last_status_updated_at=record.last_status_updated_at,
                channels=record.channels,
                save=record.save,
                is_read=record.is_read,
                content=record.content,
                rendered_content=record.rendered_content,
                entity_type=record.entity_type,
                event_id=record.event_id,
                template_id=record.template_id,
                error_message=record.error_message,
                retry_count=record.retry_count,
                delivery_attempts=record.delivery_attempts,
            )
            db.add(row)
            db.flush()
        return _row_to_record(row)

    def get_by_notification_id(
        self, notification_id: str
    ) -> Optional[NotificationRecord]:
        """Get a notification by id. Returns None if not found."""
        if not notification_id:
            return None
        db = self._session
        row = (
            db.query(NotificationModel)
            .filter(NotificationModel.notification_id == notification_id)
            .first()
        )
        if not row:
            return None
        return _row_to_record(row)

    def update_status(
        self,
        notification_id: str,
        status: str,
        error_message: Optional[str] = None,
        delivery_attempt: Optional[Dict[str, Any]] = None,
        rendered_content: Optional[Dict[str, Any]] = None,
        resolved_title: Optional[str] = None,
        resolved_message: Optional[str] = None,
    ) -> bool:
        """Update notification status and optional fields. Returns True on success."""
        if not notification_id:
            return False
        now = int(time.time())
        db = self._session
        with db.begin_nested():
            row = (
                db.query(NotificationModel)
                .filter(NotificationModel.notification_id == notification_id)
                .first()
            )
            if not row:
                return False
            row.status = status
            row.updated_at_sec = now
            row.last_status_updated_at = now
            if error_message is not None:
                row.error_message = error_message
            if delivery_attempt is not None:
                attempts = list(row.delivery_attempts or [])
                attempts.append(delivery_attempt)
                row.delivery_attempts = attempts
            if rendered_content is not None:
                row.rendered_content = rendered_content
            if resolved_title is not None or resolved_message is not None:
                content = dict(row.content or {})
                if resolved_title is not None:
                    content["title"] = resolved_title
                if resolved_message is not None:
                    content["message"] = resolved_message
                row.content = content
            db.flush()
        return True

    def get_user_notifications_paginated(
        self,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[NotificationStatus] = None,
        start_date: Optional[int] = None,
        end_date: Optional[int] = None,
        unread_only: bool = False,
        exclude_failed: bool = True,
    ) -> Dict[str, Any]:
        """Get notifications for a user with filters. Returns same shape as DynamoDB service."""
        if not user_id:
            return {"notifications": [], "total_count": 0, "has_more": False}
        page = max(1, page)
        page_size = max(1, min(page_size, 100))
        db = self._session
        q = db.query(NotificationModel).filter(NotificationModel.user_id == user_id)
        if status is not None:
            q = q.filter(NotificationModel.status == status.value)
        if start_date is not None:
            q = q.filter(NotificationModel.created_at_sec >= start_date)
        if end_date is not None:
            q = q.filter(NotificationModel.created_at_sec <= end_date)
        if unread_only:
            q = q.filter(NotificationModel.is_read.is_(False))
        if exclude_failed and (status is None or status != NotificationStatus.FAILED):
            q = q.filter(NotificationModel.status != NotificationStatus.FAILED.value)
        total_count = q.count()
        total_pages = max(1, (total_count + page_size - 1) // page_size)
        rows = (
            q.order_by(NotificationModel.created_at_sec.desc().nullslast())
            .limit(page_size)
            .offset((page - 1) * page_size)
            .all()
        )
        notifications = [_row_to_record(r) for r in rows]
        return {
            "notifications": notifications,
            "total_count": total_count,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "has_next": page < total_pages,
            "has_prev": page > 1,
        }

    def get_unread_count(self, user_id: str) -> int:
        """Return count of unread notifications for user."""
        if not user_id:
            return 0
        db = self._session
        return (
            db.query(NotificationModel)
            .filter(
                NotificationModel.user_id == user_id,
                NotificationModel.is_read.is_(False),
            )
            .count()
        )

    def mark_as_read(self, notification_id: str, user_id: str) -> bool:
        """Mark a notification as read if it belongs to user. Returns True on success."""
        if not notification_id or not user_id:
            return False
        now = int(time.time())
        db = self._session
        with db.begin_nested():
            row = (
                db.query(NotificationModel)
                .filter(
                    NotificationModel.notification_id == notification_id,
                    NotificationModel.user_id == user_id,
                )
                .first()
            )
            if not row:
                return False
            row.is_read = True
            row.updated_at_sec = now
            db.flush()
        return True

    def mark_all_as_read(self, user_id: str) -> Dict[str, Any]:
        """Mark all unread notifications for user as read. Returns {marked_count, success}."""
        if not user_id:
            return {"marked_count": 0, "success": True}
        now = int(time.time())
        db = self._session
        with db.begin_nested():
            rows = (
                db.query(NotificationModel)
                .filter(
                    NotificationModel.user_id == user_id,
                    NotificationModel.is_read.is_(False),
                )
                .all()
            )
            for row in rows:
                row.is_read = True
                row.updated_at_sec = now
            db.flush()
        return {"marked_count": len(rows), "success": True}

    def get_admin_notifications_paginated(
        self,
        page: int = 1,
        page_size: int = 20,
        user_id: Optional[str] = None,
        status: Optional[NotificationStatus] = None,
        start_date: Optional[int] = None,
        end_date: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Get notifications for admin view. If user_id provided, same as user paginated; else all with filters."""
        if user_id:
            return self.get_user_notifications_paginated(
                user_id=user_id,
                page=page,
                page_size=page_size,
                status=status,
                start_date=start_date,
                end_date=end_date,
                unread_only=False,
                exclude_failed=False,
            )
        db = self._session
        q = db.query(NotificationModel)
        if status is not None:
            q = q.filter(NotificationModel.status == status.value)
        if start_date is not None:
            q = q.filter(NotificationModel.created_at_sec >= start_date)
        if end_date is not None:
            q = q.filter(NotificationModel.created_at_sec <= end_date)
        q = q.order_by(NotificationModel.created_at_sec.desc().nullslast())
        all_rows = q.all()
        notifications = [_row_to_record(r) for r in all_rows]
        total_count = len(notifications)
        return {
            "notifications": notifications,
            "total_count": total_count,
            "total_pages": 1,
            "has_next": False,
            "has_prev": False,
            "current_page": 1,
            "page_size": total_count,
        }

    def get_user_notifications(
        self,
        user_id: str,
        limit: int = 50,
        start_date: Optional[int] = None,
        end_date: Optional[int] = None,
        last_evaluated_key: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Get notifications for user (legacy shape with last_evaluated_key). PG ignores last_evaluated_key."""
        result = self.get_user_notifications_paginated(
            user_id=user_id,
            page=1,
            page_size=limit,
            start_date=start_date,
            end_date=end_date,
            unread_only=False,
            exclude_failed=False,
        )
        return {
            "notifications": result["notifications"],
            "last_evaluated_key": None,
            "count": result["total_count"],
        }

    def get_notifications_by_status(
        self,
        status: NotificationStatus,
        limit: int = 50,
        last_evaluated_key: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Get notifications by status. PG ignores last_evaluated_key."""
        db = self._session
        rows = (
            db.query(NotificationModel)
            .filter(NotificationModel.status == status.value)
            .order_by(NotificationModel.queued_at.asc().nullslast())
            .limit(limit)
            .all()
        )
        notifications = [_row_to_record(r) for r in rows]
        return {
            "notifications": notifications,
            "last_evaluated_key": None,
            "count": len(notifications),
        }

    def list_notifications_updated_in_range(
        self,
        start_sec: int,
        end_sec: int,
    ) -> List[NotificationRecord]:
        """List notifications with updated_at_sec in [start_sec, end_sec]. For analytics."""
        db = self._session
        rows = (
            db.query(NotificationModel)
            .filter(
                NotificationModel.updated_at_sec >= start_sec,
                NotificationModel.updated_at_sec <= end_sec,
            )
            .order_by(NotificationModel.updated_at_sec.asc().nullslast())
            .all()
        )
        return [_row_to_record(r) for r in rows]

    def list_all_notifications(self, limit: int = 50000) -> List[NotificationRecord]:
        """List notifications for analytics, ordered by updated_at_sec desc. Limited by limit."""
        db = self._session
        rows = (
            db.query(NotificationModel)
            .order_by(NotificationModel.updated_at_sec.desc().nullslast())
            .limit(limit)
            .all()
        )
        return [_row_to_record(r) for r in rows]
