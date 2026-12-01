import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class NotificationStatus(str, Enum):
    QUEUED = "queued"
    SENT = "sent"
    FAILED = "failed"


class NotificationChannel(str, Enum):
    PUSH = "push"
    SMS = "sms"
    EMAIL = "email"
    IN_APP = "in_app"


class NotificationRecord(BaseModel):
    """Model for notification table record"""

    notification_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    sent_by: Optional[str] = None  # User ID who triggered the notification
    status: NotificationStatus = NotificationStatus.QUEUED
    queued_at: int = Field(default_factory=lambda: int(time.time()))
    created_at: int = Field(default_factory=lambda: int(time.time()))
    updated_at: int = Field(default_factory=lambda: int(time.time()))
    last_status_updated_at: int = Field(default_factory=lambda: int(time.time()))
    channels: List[NotificationChannel] = []
    save: bool = False
    is_read: bool = False
    content: Dict[str, Any] = {}
    rendered_content: Dict[str, Any] = Field(
        default_factory=dict
    )  # Store final rendered messages per channel
    entity_type: str = Field(default="notification")  # For time-based GSI

    # Additional fields for tracking
    event_id: Optional[str] = None
    template_id: Optional[str] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    delivery_attempts: List[Dict[str, Any]] = []

    class Config:
        use_enum_values = True


class NotificationUpdate(BaseModel):
    """Model for updating notification status"""

    notification_id: str
    status: NotificationStatus
    error_message: Optional[str] = None
    updated_at: int = Field(default_factory=lambda: int(time.time()))
    last_status_updated_at: int = Field(default_factory=lambda: int(time.time()))
    delivery_attempt: Optional[Dict[str, Any]] = None

    class Config:
        use_enum_values = True


class NotificationQuery(BaseModel):
    """Model for querying notifications"""

    user_id: Optional[str] = None
    status: Optional[NotificationStatus] = None
    start_date: Optional[int] = None  # Unix timestamp
    end_date: Optional[int] = None  # Unix timestamp
    limit: int = 50
    last_evaluated_key: Optional[Dict[str, Any]] = None

    class Config:
        use_enum_values = True
