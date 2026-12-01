from typing import Any, Dict

from pydantic import BaseModel


class NotificationPreferencesRequest(BaseModel):
    deviceToken: str
    pushNotificationEnabled: bool = True


class NotificationPreferencesResponse(BaseModel):
    success: bool
    message: str
    data: Dict[str, Any]


class UserPreferencesResponse(BaseModel):
    userId: str
    notifications: Dict[str, Any]
    pushNotificationEnabled: bool
    createdAt: int
    updatedAt: int
