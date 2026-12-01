"""Notification records: create, update status, read, mark read.

Copied from ``libs/notifications/notification_table_service.py``. Changes: the
repository calls go through ``NotificationRepository`` in one transaction each
(the ``repo_*`` module names are kept).
"""

from typing import Any, Dict, List, Optional

from libs.data_models.notification.notification_table_models import (
    NotificationChannel,
    NotificationRecord,
    NotificationStatus,
)
from libs.logging.logging import get_logger

from control_plane.database.engine import transaction
from control_plane.features.notifications.repositories.notifications import (
    NotificationRepository,
)

logger = get_logger(__name__)


# The old repository functions, each in its own transaction (the old functions
# opened and closed their own session). Kept as module names so tests can patch.
def _repo(method: str):
    def call(*args, **kwargs):
        with transaction() as db:
            return getattr(NotificationRepository(db), method)(*args, **kwargs)

    call.__name__ = method
    return call


repo_create = _repo("create")
repo_get_admin_paginated = _repo("get_admin_notifications_paginated")
repo_get = _repo("get_by_notification_id")
repo_get_by_status = _repo("get_notifications_by_status")
repo_get_unread_count = _repo("get_unread_count")
repo_get_user_notifications = _repo("get_user_notifications")
repo_get_user_paginated = _repo("get_user_notifications_paginated")
repo_mark_all_as_read = _repo("mark_all_as_read")
repo_mark_as_read = _repo("mark_as_read")
repo_update_status = _repo("update_status")


class NotificationTableService:
    """Service for managing notification table operations"""

    def __init__(self):
        pass

    def create_notification_record(
        self,
        user_id: str,
        channels: List[NotificationChannel],
        content: Dict[str, Any],
        event_id: Optional[str] = None,
        sent_by: Optional[str] = None,
        save: bool = False,
    ) -> NotificationRecord:
        """Create a new notification record"""

        record = NotificationRecord(
            user_id=user_id,
            sent_by=sent_by,
            channels=channels,
            content=content,
            save=save,
            event_id=event_id,
        )

        try:
            repo_create(record)
        except Exception as pg_err:
            logger.warning(f"PG create notification failed: {pg_err}")

        return record

    def update_notification_status(
        self,
        notification_id: str,
        status: NotificationStatus,
        error_message: Optional[str] = None,
        delivery_attempt: Optional[Dict[str, Any]] = None,
        rendered_content: Optional[Dict[str, Any]] = None,
        resolved_title: Optional[str] = None,
        resolved_message: Optional[str] = None,
    ) -> bool:
        """Update notification status. Write to Postgres only (DynamoDB write commented out)."""

        try:
            repo_update_status(
                notification_id=notification_id,
                status=status.value,
                error_message=error_message,
                delivery_attempt=delivery_attempt,
                rendered_content=rendered_content,
                resolved_title=resolved_title,
                resolved_message=resolved_message,
            )
            return True
        except Exception as pg_err:
            logger.warning(f"PG update status failed: {pg_err}")
            return False

    def get_notification(self, notification_id: str) -> Optional[NotificationRecord]:
        """Get a notification by ID (read from PG)."""
        try:
            return repo_get(notification_id)
        except Exception as e:
            logger.error(f"Failed to get notification: {e}")
            return None

    def get_user_notifications(
        self,
        user_id: str,
        limit: int = 50,
        start_date: Optional[int] = None,
        end_date: Optional[int] = None,
        last_evaluated_key: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Get notifications for a user (read from PG)."""
        try:
            return repo_get_user_notifications(
                user_id=user_id,
                limit=limit,
                start_date=start_date,
                end_date=end_date,
                last_evaluated_key=last_evaluated_key,
            )
        except Exception as e:
            logger.error(f"Failed to get user notifications: {e}")
            return {"notifications": [], "last_evaluated_key": None}

    def get_notifications_by_status(
        self,
        status: NotificationStatus,
        limit: int = 50,
        last_evaluated_key: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Get notifications by status (read from PG)."""
        try:
            return repo_get_by_status(
                status=status,
                limit=limit,
                last_evaluated_key=last_evaluated_key,
            )
        except Exception as e:
            logger.error(f"Failed to get notifications by status: {e}")
            return {"notifications": [], "last_evaluated_key": None}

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
        """Get all notifications for a user with filtering (read from PG)."""
        try:
            return repo_get_user_paginated(
                user_id=user_id,
                page=page,
                page_size=page_size,
                status=status,
                start_date=start_date,
                end_date=end_date,
                unread_only=unread_only,
                exclude_failed=exclude_failed,
            )
        except Exception as e:
            logger.error(f"Failed to get user notifications: {e}")
            return {"notifications": [], "total_count": 0, "has_more": False}

    def mark_as_read(self, notification_id: str, user_id: str) -> bool:
        """Mark a notification as read. Write to Postgres only (DynamoDB write commented out)."""
        try:
            ok = repo_mark_as_read(notification_id, user_id)
            if ok:
                logger.info(f"Marked notification {notification_id} as read")
            return ok
        except Exception as pg_err:
            logger.warning(f"PG mark_as_read failed: {pg_err}")
            return False

    def mark_all_as_read(self, user_id: str) -> Dict[str, Any]:
        """Mark all notifications as read for a user. Write to Postgres only (DynamoDB write commented out)."""
        try:
            return repo_mark_all_as_read(user_id)
        except Exception as pg_err:
            logger.warning(f"PG mark_all_as_read failed: {pg_err}")
            return {"marked_count": 0, "success": False}

    def get_unread_count(self, user_id: str) -> int:
        """Get total count of unread notifications for a user (read from PG)."""
        try:
            return repo_get_unread_count(user_id)
        except Exception as e:
            logger.error(f"Failed to get unread count for user {user_id}: {e}")
            return 0

    def get_admin_notifications_paginated(
        self,
        page: int = 1,
        page_size: int = 20,
        user_id: Optional[str] = None,
        status: Optional[NotificationStatus] = None,
        start_date: Optional[int] = None,
        end_date: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Get all notifications for admin view (read from PG)."""
        try:
            return repo_get_admin_paginated(
                page=page,
                page_size=page_size,
                user_id=user_id,
                status=status,
                start_date=start_date,
                end_date=end_date,
            )
        except Exception as e:
            logger.error(f"Failed to get admin notifications: {e}")
            return {"notifications": [], "total_count": 0, "has_more": False}

    def _record_to_item(self, record: NotificationRecord) -> Dict[str, Any]:
        """Convert notification record to DynamoDB item"""
        item = record.model_dump(exclude_none=True)

        # Map field names for DynamoDB
        item["notificationId"] = item.pop("notification_id")
        item["userId"] = item.pop("user_id")
        item["sentBy"] = item.pop("sent_by", None)
        item["queuedAt"] = item.pop("queued_at")
        item["createdAt"] = item.pop("created_at")
        item["updatedAt"] = item.pop("updated_at")
        item["lastStatusUpdatedAt"] = item.pop("last_status_updated_at")
        item["isRead"] = item.pop("is_read")
        item["eventId"] = item.pop("event_id", None)
        item["templateId"] = item.pop("template_id", None)
        item["errorMessage"] = item.pop("error_message", None)
        item["retryCount"] = item.pop("retry_count", 0)
        item["deliveryAttempts"] = item.pop("delivery_attempts", [])
        item["renderedContent"] = item.pop("rendered_content", {})
        item["entityType"] = item.pop("entity_type", "notification")

        # Remove None values
        return {k: v for k, v in item.items() if v is not None}

    def _item_to_record(self, item: Dict[str, Any]) -> NotificationRecord:
        """Convert DynamoDB item to notification record"""
        # Map field names from DynamoDB with required field defaults
        record_data = {
            "notification_id": item.get("notificationId", "unknown"),
            "user_id": item.get("userId", "unknown"),
            "sent_by": item.get("sentBy"),
            "status": item.get("status", "unknown"),
            "queued_at": item.get("queuedAt", 0),
            "created_at": item.get("createdAt", 0),
            "updated_at": item.get("updatedAt", 0),
            "last_status_updated_at": item.get("lastStatusUpdatedAt", 0),
            "channels": item.get("channels", []),
            "save": item.get("save", False),
            "is_read": item.get("isRead", False),
            "content": item.get("content", {}),
            "rendered_content": item.get("renderedContent", {}),
            "entity_type": item.get("entityType", "notification"),
            "event_id": item.get("eventId"),
            "template_id": item.get("templateId"),
            "error_message": item.get("errorMessage"),
            "retry_count": item.get("retryCount", 0),
            "delivery_attempts": item.get("deliveryAttempts", []),
        }

        # Remove None values but keep required fields with defaults
        record_data = {k: v for k, v in record_data.items() if v is not None}

        return NotificationRecord(**record_data)
