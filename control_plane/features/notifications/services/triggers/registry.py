"""Copied from ``processors/notification_trigger_processors/registry.py``; unchanged apart from imports."""

from __future__ import annotations

from control_plane.features.notifications.services.triggers.base import BaseTrigger


class TriggerRegistry:
    """Simple in-memory registry for supported trigger types."""

    def __init__(self, triggers: list[BaseTrigger]):
        self._triggers = {trigger.trigger_type: trigger for trigger in triggers}

    def get(self, trigger_type: str) -> BaseTrigger:
        if trigger_type not in self._triggers:
            raise KeyError(f"Unsupported trigger type: {trigger_type}")
        return self._triggers[trigger_type]

    def list_supported_types(self) -> list[str]:
        return sorted(self._triggers)
