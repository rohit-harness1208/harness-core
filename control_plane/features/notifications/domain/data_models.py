"""Copied from ``libs/notifications/notification_data_models.py``; unchanged apart from imports."""

from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict


class MessageMap(str, Enum):
    SYSTEM_TEST = "system.test"
    CUSTOM_NOTIFICATION = "custom.notification"
    POST_CALL_SUMMARY_COMPLETED = "post_call.summary_completed"
    ALERT_NEW = "alert.new"
    ALERT_RECEIVED = "alert.received"
    INSIGHT_SUMMARY_NEW = "insight_summary.new"
    PRECALL_VOICE_TRANSCRIPT_READY = "precall.voice_transcript_ready"
    USAGE_INACTIVE_2D = "usage.inactive_2d"
    REMINDER_MONDAY_PRECALL = "reminder.monday_precall"
    REMINDER_FRIDAY_POSTCALL = "reminder.friday_postcall"
    # Roster lifecycle events — delivered via email channel only.
    ROSTER_ACCESS_GRANTED = "roster.access_granted"
    ROSTER_ACCESS_REVOKED = "roster.access_revoked"


class NotificationVariables(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: Optional[str] = None


class NotificationMethod(str, Enum):
    PUSH = "push"
    IN_APP = "in_app"
    EMAIL = "email"


class MediaType(str, Enum):
    TEXT = "text"
    MEDIA = "media"


class NotificationConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    tokens: Optional[List[str]] = None
    title: Optional[str] = None
    message: Optional[str] = None
    user_id: Optional[Union[str, List[str]]] = None
    event_id: Optional[MessageMap] = None
    save: bool = False
    variables: Optional[NotificationVariables] = None
    media_type: Optional[MediaType] = None
    is_template: Optional[bool] = None
    allow_duplicates: Optional[bool] = None
    deduplication_id: Optional[str] = None
    # References for navigation - provides values for params defined in template navigation
    references: Optional[Dict[str, Any]] = None
    tenant_id: Optional[str] = None
