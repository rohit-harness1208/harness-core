"""The notifications feature's public class.

``Notifications`` offers what the ``/notification`` and ``/admin/notification``
routes use today, plus ``enqueue`` for other features to send a notification.
Each method hands off to the copied service, constructed as the old routes did:
the user notification service once (the old route module made one at import),
the admin services on first use (the old route's lazy globals), and a new
``NotificationEnqueue`` per enqueue (the old admin send made one per request).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from libs.data_models.notification.notification_models import (
    AdminNotificationHistoryRequest,
    AdminNotificationHistoryResponse,
    AdminUsersListResponse,
    NotificationListRequest,
    NotificationListResponse,
    NotificationRequest,
    NotificationResponse,
)

from control_plane.database.engine import transaction
from control_plane.features.notifications.domain.data_models import (
    NotificationConfig,
    NotificationMethod,
)
from control_plane.features.notifications.repositories.notifications import (
    NotificationRepository,
)
from control_plane.features.notifications.services.admin_notifications import (
    NotificationService as AdminNotificationService,
)
from control_plane.features.notifications.services.enqueue import NotificationEnqueue
from control_plane.features.notifications.services.system_variables import (
    SystemVariablesService,
)
from control_plane.features.notifications.services.user_notifications import (
    NotificationService,
)


class Notifications:
    def __init__(self, user_notifications: NotificationService | None = None) -> None:
        self._user = user_notifications or NotificationService()
        self._admin: AdminNotificationService | None = None
        self._variables: SystemVariablesService | None = None

    # ---------- a user's notifications ----------

    async def send(
        self, request: NotificationRequest, sent_by: Optional[str] = None
    ) -> NotificationResponse:
        return await self._user.send_notification(request, sent_by)

    async def list_for_user(
        self, user_id: str, request: NotificationListRequest
    ) -> NotificationListResponse:
        return await self._user.get_user_notifications(user_id=user_id, request=request)

    def mark_read(self, notification_id: str, user_id: str) -> bool:
        return self._user.notification_table_service.mark_as_read(
            notification_id=notification_id, user_id=user_id
        )

    async def mark_all_read(self, user_id: str) -> dict:
        return await self._user.mark_all_notifications_as_read(user_id)

    # ---------- admin ----------

    def system_variables(self) -> List[Dict[str, str]]:
        if self._variables is None:
            self._variables = SystemVariablesService()
        return self._variables.get_available_variables()

    def _admin_service(self) -> AdminNotificationService:
        if self._admin is None:
            self._admin = AdminNotificationService()
        return self._admin

    def admin_users(self) -> AdminUsersListResponse:
        return self._admin_service().get_available_users()

    def admin_history(
        self, request: AdminNotificationHistoryRequest
    ) -> AdminNotificationHistoryResponse:
        return self._admin_service().get_notification_history(request)

    # ---------- for analytics (phase 7) ----------

    def list_notifications_updated_in_range(self, *args: Any, **kwargs: Any) -> list:
        """Old ``notification_repository.list_notifications_updated_in_range``
        (same arguments). One transaction."""
        with transaction() as db:
            return NotificationRepository(db).list_notifications_updated_in_range(
                *args, **kwargs
            )

    def list_all_notifications(self, *args: Any, **kwargs: Any) -> list:
        """Old ``notification_repository.list_all_notifications``."""
        with transaction() as db:
            return NotificationRepository(db).list_all_notifications(*args, **kwargs)

    def enqueuer(self) -> NotificationEnqueue:
        """A new ``NotificationEnqueue`` (the old admin send built one per
        request, outside its enqueue error handling)."""
        return NotificationEnqueue()

    # ---------- for other features ----------

    def enqueue(
        self,
        config: NotificationConfig,
        methods: List[NotificationMethod],
        delay_seconds: int = 0,
        notification_id: Optional[str] = None,
    ) -> Any:
        """Put a notification on the notification queue (``NotificationEnqueue``)."""
        return self.enqueuer().enqueue(
            config=config,
            methods=methods,
            delay_seconds=delay_seconds,
            notification_id=notification_id,
        )
