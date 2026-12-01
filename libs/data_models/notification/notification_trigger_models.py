from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class CronScheduleConfig(BaseModel):
    """Cron expression fields understood by APScheduler CronTrigger."""

    minute: str = "*"
    hour: str = "*"
    day: str = "*"
    month: str = "*"
    day_of_week: str = "*"

    def as_kwargs(self) -> dict[str, str]:
        return {
            "minute": self.minute,
            "hour": self.hour,
            "day": self.day,
            "month": self.month,
            "day_of_week": self.day_of_week,
        }


class TriggerNotificationConfig(BaseModel):
    """Notification metadata attached to a trigger schedule."""

    event_id: str
    methods: list[str] = Field(default_factory=lambda: ["push", "in_app"])
    references: dict[str, Any] = Field(default_factory=dict)


class TriggerScheduleDefinition(BaseModel):
    """Configurable trigger instance loaded by the scheduler."""

    schedule_id: str
    trigger_type: str
    enabled: bool = True
    timezone: str = "UTC"
    cron: CronScheduleConfig
    notification: TriggerNotificationConfig
    params: dict[str, Any] = Field(default_factory=dict)
    preference_key: str | None = None
    tenant_name: str | None = None


class TriggerScheduleCatalog(BaseModel):
    """Root config document for all configured trigger schedules."""

    schedules: list[TriggerScheduleDefinition] = Field(default_factory=list)


class TriggerJobMessage(BaseModel):
    """Scheduler-to-processor execution request."""

    schedule_id: str
    trigger_type: str
    fired_at: datetime
    timezone: str = "UTC"
    notification: TriggerNotificationConfig
    params: dict[str, Any] = Field(default_factory=dict)
    preference_key: str | None = None
    tenant_name: str | None = None
