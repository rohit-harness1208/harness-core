"""``/user/preferences``: push-notification preferences.

Copied from ``user_preferences.routes.user_preferences``. Same paths, methods,
status codes and bodies. Changes: ``CurrentUser`` (behind the ``protected``
group) instead of ``get_required_user``; the work goes through
``Conversations`` (``get_conversations``) instead of a module-level
``UserPreferencesService``.
"""

from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException
from libs.data_models.user_preferences import (
    NotificationPreferencesRequest,
    NotificationPreferencesResponse,
    UserPreferencesResponse,
)
from libs.logging.logging import get_logger

from control_plane.api.dependencies import get_conversations
from control_plane.auth.dependencies import CurrentTenant, CurrentUser
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)

preferences_router = APIRouter(prefix="/user/preferences", tags=["user-preferences"])

ConversationsDep = Annotated[Conversations, Depends(get_conversations)]


@preferences_router.post(
    "/notifications", response_model=NotificationPreferencesResponse
)
async def update_notification_preferences(
    request: NotificationPreferencesRequest,
    user: CurrentUser,
    tenant: CurrentTenant,
    conversations: ConversationsDep,
) -> NotificationPreferencesResponse:
    """
    Update user notification preferences and manage SNS endpoints.

    This endpoint:
    - Creates/updates SNS endpoint for the device token
    - Stores user preferences in DynamoDB
    - Returns the SNS endpoint ARN for reference
    """
    try:
        result = await conversations.update_notification_preferences(
            user_id=user.sub or user.id,
            device_token=request.deviceToken,
            push_notification_enabled=request.pushNotificationEnabled,
            tenant_id=tenant.data_tenant,
        )

        return NotificationPreferencesResponse(
            success=True,
            message="Notification preferences updated successfully",
            data=result,
        )

    except ValueError as e:
        logger.error(f"Invalid request for user {user.sub}: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(
            f"Error updating notification preferences for user {user.sub}: {str(e)}"
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@preferences_router.get(
    "/notifications", response_model=Optional[UserPreferencesResponse]
)
async def get_notification_preferences(
    user: CurrentUser,
    conversations: ConversationsDep,
) -> Optional[UserPreferencesResponse]:
    """
    Get user notification preferences.

    Returns the user's current notification settings including:
    - Device tokens
    - SNS endpoints
    - Push notification enabled status
    """
    try:
        logger.info(f"Getting notification preferences for user: {user.sub}")

        preferences = await conversations.get_preferences(user.sub or user.id)

        if not preferences:
            return None

        return UserPreferencesResponse(**preferences)

    except Exception as e:
        logger.error(
            f"Error getting notification preferences for user {user.sub}: {str(e)}"
        )
        raise HTTPException(status_code=500, detail="Internal server error")


@preferences_router.delete("/notifications")
async def disable_notification_preferences(
    user: CurrentUser,
    tenant: CurrentTenant,
    conversations: ConversationsDep,
) -> NotificationPreferencesResponse:
    """
    Disable push notifications for user.

    This endpoint:
    - Disables push notifications in user preferences
    - Keeps device tokens for potential re-enabling
    - Does not delete SNS endpoints (they remain disabled)
    """
    try:
        logger.info(f"Disabling notification preferences for user: {user.sub}")

        # Get current preferences to preserve device tokens
        current_preferences = await conversations.get_preferences(user.sub or user.id)

        device_token = ""
        if current_preferences and "notifications" in current_preferences:
            device_tokens = (
                current_preferences["notifications"]
                .get("push", {})
                .get("deviceTokens", [])
            )
            device_token = device_tokens[0] if device_tokens else ""

        result = await conversations.update_notification_preferences(
            user_id=user.sub or user.id,
            device_token=device_token,
            push_notification_enabled=False,
            tenant_id=tenant.data_tenant,
        )

        return NotificationPreferencesResponse(
            success=True,
            message="Push notifications disabled successfully",
            data=result,
        )

    except Exception as e:
        logger.error(
            f"Error disabling notification preferences for user {user.sub}: {str(e)}"
        )
        raise HTTPException(status_code=500, detail="Internal server error")
