"""The scheduler's settings.

Copied from ``scheduler/config.py``. Changes: ``from_settings`` reads the
trigger queue URL (``events.notification_trigger_queue_url``) and the schedule
file (``notifications.trigger_schedules_file``) from Settings instead of
``from_env`` reading the environment; same defaults and the same error when the
queue is not configured. The bundled ``default_schedules.json`` sits next to
this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from control_plane.config import Settings


@dataclass(frozen=True)
class SchedulerSettings:
    port: int
    trigger_queue_url: str
    definitions_file: Path
    reload_seconds: int
    default_timezone: str
    job_misfire_grace_seconds: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "SchedulerSettings":
        trigger_queue_url = settings.events.notification_trigger_queue_url
        if not trigger_queue_url:
            raise ValueError(
                "AWS_SQS_NOTIFICATION_TRIGGER_JOB_QUEUE_URL must be configured"
            )

        # The default applies only when the variable is unset (os.getenv's
        # default); a blank value is used as-is, as before.
        schedules_file = settings.notifications.trigger_schedules_file
        definitions_file = Path(
            schedules_file
            if schedules_file is not None
            else str(Path(__file__).resolve().parent / "default_schedules.json")
        )

        return cls(
            port=8002,
            trigger_queue_url=trigger_queue_url,
            definitions_file=definitions_file,
            reload_seconds=60,
            default_timezone="America/Los_Angeles",
            job_misfire_grace_seconds=300,
        )
