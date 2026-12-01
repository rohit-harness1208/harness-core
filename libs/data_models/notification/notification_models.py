from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from libs.data_models.notification.notification_table_models import NotificationChannel
from libs.notifications.notification_data_models import (
    MessageMap,
    NotificationVariables,
)


class NotificationRequest(BaseModel):
    """Simplified request model for sending notifications"""

    user_id: str = Field(..., description="User ID to send notification to")
    channels: List[NotificationChannel] = Field(
        ..., description="Notification channels to use"
    )
    variables: Dict[str, Any] = Field(
        default_factory=dict, description="Template variables"
    )
    title: str = Field(..., description="Notification title")
    message: str = Field(..., description="Notification message")
    event_id: MessageMap = Field(..., description="Event type from MessageMap")


class NotificationResponse(BaseModel):
    """Response model for notification operations"""

    success: bool = Field(
        ..., description="Whether the notification was queued successfully"
    )
    message_id: Optional[str] = Field(None, description="SQS message ID if successful")
    queue_url: Optional[str] = Field(None, description="Queue URL used")
    user_id: str = Field(..., description="User ID the notification was sent to")
    event_id: str = Field(..., description="Event ID that was processed")
    notification_id: Optional[str] = Field(
        None, description="Database notification record ID"
    )
    error: Optional[str] = Field(None, description="Error message if failed")


class NotificationTestRequest(BaseModel):
    """Request model for testing notifications"""

    tokens: List[str] = Field(..., description="Device tokens to test with")
    title: Optional[str] = Field(
        "Test Notification", description="Test notification title"
    )
    message: Optional[str] = Field(
        "This is a test notification", description="Test notification message"
    )
    variables: Optional[NotificationVariables] = Field(
        None, description="Template variables for testing"
    )


class NotificationListRequest(BaseModel):
    """Request model for listing user notifications"""

    page: int = Field(1, description="Page number (1-based)", ge=1)
    page_size: int = Field(20, description="Number of results per page", ge=1, le=100)
    status: Optional[str] = Field(
        None, description="Filter by status (queued, sent, failed)"
    )
    channel: Optional[NotificationChannel] = Field(
        None, description="Filter by notification channel"
    )
    start_date: Optional[str] = Field(
        None, description="Start date filter (ISO format)"
    )
    end_date: Optional[str] = Field(None, description="End date filter (ISO format)")
    unread_only: Optional[bool] = Field(
        False, description="Show only unread notifications"
    )


class NotificationListResponse(BaseModel):
    """Response model for listing user notifications"""

    notifications: List[dict] = Field(..., description="List of notifications")
    pagination: dict = Field(..., description="Pagination information")
    filters_applied: dict = Field(..., description="Applied filters summary")


@dataclass
class SystemVariable:
    """Represents a system variable definition."""

    key: str
    type: str
    description: str
    source: str  # Where the data comes from (cognito, tam_seeder, etc.)


class SystemVariableResponse(BaseModel):
    """Response model for system variable."""

    key: str
    type: str
    description: str
    source: str


class SystemVariablesListResponse(BaseModel):
    """Response model for system variables list."""

    variables: List[SystemVariableResponse]


class AdminBulkNotificationRequest(BaseModel):
    """Request model for admin bulk notification sending."""

    users: List[str] = Field(
        ..., description="List of user IDs to send notification to"
    )
    save: bool = Field(
        True,
        description="Whether to save notification records in DB (false = filter out from user list API)",
    )
    title: str = Field(..., description="Notification title with variable placeholders")
    message: str = Field(
        ..., description="Notification message with variable placeholders"
    )
    variables: Dict[str, Any] = Field(
        default_factory=dict, description="Custom template variables"
    )
    channels: List[str] = Field(
        ..., description="Notification channels: in_app, push, email, sms"
    )


class AdminBulkNotificationResponse(BaseModel):
    """Response model for admin bulk notification sending."""

    success: bool = Field(
        ..., description="Whether the bulk notification was enqueued successfully"
    )
    total_users: int = Field(..., description="Total number of users to notify")
    enqueued_count: int = Field(
        ..., description="Number of notifications successfully enqueued"
    )
    failed_count: int = Field(
        ..., description="Number of notifications that failed to enqueue"
    )
    message_ids: List[str] = Field(
        ..., description="SQS message IDs for successful enqueues"
    )
    errors: List[str] = Field(
        default_factory=list, description="Error messages for failed enqueues"
    )


class AdminUserResponse(BaseModel):
    """Response model for a single admin user."""

    user_id: str = Field(..., description="Cognito user ID (sub)")
    email: Optional[str] = Field(None, description="User email from Cognito")
    first_name: Optional[str] = Field(None, description="User first name from TAM data")
    last_name: Optional[str] = Field(None, description="User last name from TAM data")
    unix_id: Optional[str] = Field(None, description="Unix ID from TAM data")
    team_code: Optional[str] = Field(None, description="Team code from TAM data")
    tenant: Optional[str] = Field(None, description="Tenant from TAM data")
    email_verified: Optional[str] = Field(None, description="Email verification status")


class AdminUsersListResponse(BaseModel):
    """Response model for admin users list."""

    users: List[AdminUserResponse] = Field(..., description="List of users")
    total_count: int = Field(..., description="Total number of users available")
    tam_count: int = Field(..., description="Number of users with TAM data")
    cognito_count: int = Field(..., description="Number of users with Cognito data")


class AdminNotificationHistoryRequest(BaseModel):
    """Request model for listing notification history."""

    page: int = Field(1, description="Page number (1-based)", ge=1)
    page_size: int = Field(20, description="Number of results per page", ge=1, le=100)
    user_id: Optional[str] = Field(None, description="Filter by specific user ID")
    status: Optional[str] = Field(
        None, description="Filter by status (queued, sent, failed)"
    )
    date_from: Optional[str] = Field(None, description="Start date filter (ISO format)")
    date_to: Optional[str] = Field(None, description="End date filter (ISO format)")


class AdminNotificationHistoryItem(BaseModel):
    """Response model for a single notification history item."""

    notification_id: str = Field(..., description="Notification ID")
    user_id: str = Field(..., description="User ID the notification was sent to")
    is_read: bool = Field(..., description="Whether the notification has been read")
    queued_at: int = Field(
        ..., description="Timestamp when notification was queued (epoch)"
    )
    created_at: int = Field(
        ..., description="Timestamp when notification was created (epoch)"
    )
    updated_at: int = Field(
        ..., description="Timestamp when notification was last updated (epoch)"
    )
    status: str = Field(..., description="Notification status")
    sent_by: Optional[str] = Field(
        None, description="User ID who sent the notification"
    )
    title: Optional[str] = Field(None, description="Notification title")
    message: Optional[str] = Field(None, description="Notification message")
    event_id: Optional[str] = Field(None, description="Event ID")
    channels: List[str] = Field(
        default_factory=list, description="Notification channels used"
    )


class AdminNotificationHistoryResponse(BaseModel):
    """Response model for notification history listing."""

    notifications: List[AdminNotificationHistoryItem] = Field(
        ..., description="List of notifications"
    )
    pagination: Dict[str, Any] = Field(..., description="Pagination information")
    filters_applied: Dict[str, Any] = Field(..., description="Applied filters summary")
