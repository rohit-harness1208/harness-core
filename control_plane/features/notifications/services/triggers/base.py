"""Copied from ``processors/notification_trigger_processors/base_trigger.py``; unchanged apart from imports."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from libs.data_models.notification.notification_trigger_models import TriggerJobMessage


@dataclass(frozen=True)
class NotificationIntent:
    """A single end-user notification decided by a trigger."""

    user_id: str
    event_id: str
    references: dict[str, Any] = field(default_factory=dict)
    methods: list[str] | None = None
    title: str | None = None
    message: str | None = None


class BaseTrigger(ABC):
    """Interface implemented by all supported trigger types."""

    trigger_type: str

    @abstractmethod
    async def evaluate(self, request: TriggerJobMessage) -> list[NotificationIntent]:
        """Return notifications that should be emitted for the given job."""
