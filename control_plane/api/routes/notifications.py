"""``/notification``: a user's notification inbox, and super-admin send.

Copied from ``notification/routes/notification.py``. Same paths, methods,
status codes and bodies. Changes: ``CurrentUser`` (behind the ``protected``
group) instead of ``get_required_user``; the work goes through
``Notifications`` (``get_notifications``); the super-admin list comes from
Settings (``auth.system_super_admin_list``, the same stripped, non-empty
emails).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from libs.data_models.notification.notification_models import (
    NotificationListRequest,
    NotificationListResponse,
    NotificationRequest,
    NotificationResponse,
)

from control_plane.api.dependencies import get_notifications
from control_plane.auth.dependencies import CurrentUser
from control_plane.config import get_settings
from control_plane.features.notifications import Notifications

notifications_router = APIRouter(prefix="/notification", tags=["notification"])

NotificationsDep = Annotated[Notifications, Depends(get_notifications)]


@notifications_router.post("/send", response_model=NotificationResponse)
async def send_notification(
    request: NotificationRequest,
    user: CurrentUser,
    notifications: NotificationsDep,
) -> NotificationResponse:
    """
    Send a push notification by enqueueing it to SQS.

    This endpoint validates the user authentication and enqueues the notification
    for processing by the notification processor.
    """
    try:
        # Validate user has permission to send notifications for this user_id

        super_admin_list = list(get_settings().auth.system_super_admin_list)
        is_super_admin = user and user.email and user.email.strip() in super_admin_list

        # Only Super Admins Can Send Notifications
        if not is_super_admin:
            raise HTTPException(status_code=403, detail="Access denied")

        # Send notification via service
        response = await notifications.send(request)

        if not response.success:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to enqueue notification: {response.error}",
            )

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error sending notification: {str(e)}"
        )


@notifications_router.get("/list", response_model=NotificationListResponse)
async def get_user_notifications(
    user: CurrentUser,
    notifications: NotificationsDep,
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(
        20, ge=1, le=100, description="Number of results per page (max 100)"
    ),
    status: str = None,
    channel: str = None,
    start_date: str = None,
    end_date: str = None,
    unread_only: bool = False,
) -> NotificationListResponse:
    """
    Get paginated notifications for the authenticated user with optional filtering.

    Args:
        page: Page number (1-based)
        page_size: Number of results per page (1-100)
        status: Filter by status (queued, sent, failed)
        channel: Filter by notification channel (push, in_app, sms, email)
        start_date: Start date filter (ISO format)
        end_date: End date filter (ISO format)
        unread_only: Show only unread notifications
        user: Authenticated user from JWT

    Returns:
        NotificationListResponse with notifications and pagination info
    """
    try:
        # Convert channel string to NotificationChannel if provided
        channel_filter = None
        if channel:
            from libs.data_models.notification.notification_table_models import (
                NotificationChannel,
            )

            try:
                channel_filter = NotificationChannel(channel.lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid channel: {channel}. Valid channels: {[c.value for c in NotificationChannel]}",
                )

        # Create request object
        request = NotificationListRequest(
            page=page,
            page_size=page_size,
            status=status,
            channel=channel_filter,
            start_date=start_date,
            end_date=end_date,
            unread_only=unread_only,
        )

        # Get notifications for the authenticated user
        result = await notifications.list_for_user(
            user_id=user.sub or user.id, request=request
        )

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error retrieving notifications: {str(e)}"
        )


@notifications_router.patch("/{notification_id}/read")
async def mark_notification_as_read(
    notification_id: str,
    user: CurrentUser,
    notifications: NotificationsDep,
) -> dict:
    """
    Mark a specific notification as read for the authenticated user.

    Args:
        notification_id: ID of the notification to mark as read
        user: Authenticated user from JWT

    Returns:
        Success status
    """
    try:
        # Mark notification as read (only if it belongs to the user)
        success = notifications.mark_read(
            notification_id=notification_id,
            user_id=user.sub or user.id,
        )

        if not success:
            raise HTTPException(
                status_code=404,
                detail="Notification not found or not authorized to modify",
            )

        return {"success": True, "message": "Notification marked as read"}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error marking notification as read: {str(e)}"
        )


@notifications_router.patch("/mark-all-read")
async def mark_all_notifications_as_read(
    user: CurrentUser,
    notifications: NotificationsDep,
) -> dict:
    """
    Mark all notifications as read for the authenticated user.

    Returns:
        Success status and count of marked notifications
    """
    try:
        result = await notifications.mark_all_read(user.sub or user.id)

        if not result.get("success", False):
            raise HTTPException(
                status_code=500,
                detail=f"Failed to mark notifications as read: {result.get('error', 'Unknown error')}",
            )

        return {
            "success": True,
            "message": f"Marked {result.get('marked_count', 0)} notifications as read",
            "marked_count": result.get("marked_count", 0),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error marking all notifications as read: {str(e)}"
        )
