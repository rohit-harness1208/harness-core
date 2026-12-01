"""Build the notifications feature's jobs and register them with the worker.

Same queues as ``processors/app.py``: a job starts only when its queue URL is
configured (the worker skips an unconfigured queue with a warning, as the old
``if queue_url`` checks did). ``wait_time_seconds=0``: the old processors
polled with ``WaitTimeSeconds=int(0.5)`` (no long poll). Each handler is built
on its first message, as the old processors were built only when their queue
was configured (building one makes AWS clients).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from control_plane.config import Settings
from control_plane.events import Job, JobRegistry
from control_plane.features.notifications.jobs import (
    EvaluateTriggerJob,
    IngestExternalNotifications,
    SendNotification,
)


class _BuiltOnFirstMessage:
    """Build the handler on its first message, then reuse it."""

    def __init__(self, build: Callable[[], Any]):
        self._build = build
        self._handler: Any = None

    async def __call__(self, message: dict) -> None:
        if self._handler is None:
            self._handler = self._build()
        await self._handler(message)


def register_jobs(registry: JobRegistry, settings: Settings) -> None:
    registry.add(
        Job(
            "send_notification",
            "notification",
            on_other=_BuiltOnFirstMessage(SendNotification),
            wait_time_seconds=0,
            # The old loop read the body itself and polled again at once.
            raw=True,
            polling_wait_seconds=0,
        )
    )
    registry.add(
        Job(
            "ingest_external_notifications",
            "notification_ingestion",
            on_other=_BuiltOnFirstMessage(IngestExternalNotifications),
            # BaseAsyncProcessor kept aws_sqs_consumer's default 1s long poll.
            wait_time_seconds=1,
            # Any body starts the ingestion, as before (the body is never read).
            raw=True,
        )
    )
    registry.add(
        Job(
            "evaluate_notification_trigger",
            "notification_trigger",
            on_other=_BuiltOnFirstMessage(
                lambda: EvaluateTriggerJob(
                    settings.events.notification_trigger_queue_url
                )
            ),
            wait_time_seconds=0,
            # The old loop read the body itself and polled again at once.
            raw=True,
            polling_wait_seconds=0,
        )
    )
