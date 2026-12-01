"""Build the voice feature's real objects and register its jobs.

- ``vapi_end_of_call_report`` (end-of-call queue): fetch the report from S3 and
  process it (``services.end_of_call``), as ``VapiEndOfCallWebhookProcessor``.
- ``archive_vapi_webhook`` (webhook queue): store every webhook in S3, as
  ``VapiWebhookProcessor`` (raw: it read the body itself; long poll 1s, 0.5s
  between polls, watchdog on, the queue's own visibility timeout).
"""

from __future__ import annotations

from control_plane.config import Settings
from control_plane.events import Job, JobRegistry
from control_plane.features.voice.jobs import ArchiveWebhook, EndOfCallReport
from control_plane.features.voice.services.end_of_call import (
    process_end_of_call_report,
)
from control_plane.features.voice.services.webhook_s3 import (
    handle_s3_reference_message,
)


def register_jobs(registry: JobRegistry, settings: Settings) -> None:
    registry.add(
        Job(
            "vapi_end_of_call_report",
            "end_of_call",
            on_other=EndOfCallReport(
                fetch=handle_s3_reference_message, process=process_end_of_call_report
            ),
            # The end-of-call queue's visibility timeout and watchdog today.
            visibility_timeout=360,
            watchdog=True,
        )
    )
    registry.add(
        Job(
            "archive_vapi_webhook",
            "vapi_webhook",
            on_other=ArchiveWebhook(),
            raw=True,
            wait_time_seconds=1,
            polling_wait_seconds=0.5,
            watchdog=True,
        )
    )
