"""Load the scheduler's schedule definitions from a JSON file.

Copied from ``scheduler/schedule_store.py``; unchanged apart from imports.
"""

from __future__ import annotations

import json
from pathlib import Path

from libs.data_models.notification.notification_trigger_models import (
    TriggerScheduleCatalog,
)


class JsonScheduleStore:
    """Loads scheduler definitions from a JSON file."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> TriggerScheduleCatalog:
        if not self.path.exists():
            raise FileNotFoundError(f"Schedule file not found: {self.path}")

        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        return TriggerScheduleCatalog.model_validate(data)
