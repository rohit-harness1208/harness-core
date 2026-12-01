"""Build the analytics feature's jobs and register them with the worker.

- ``extract_features`` (end-of-call queue, shared with voice's report job):
  re-runs feature extraction after a summary edit, now this feature's copy of
  ``process_feature_extraction_only``.
- ``analytics_job`` and ``run_categorizer``: the old ``AnalyticsJobProcessorV2``
  and ``RunCategorizerProcessor`` queues. Same as ``processors/app.py``: each
  starts only when its queue URL is configured; ``raw`` (the handler reads the
  body itself, a bad body fails and is kept for retry), the old consumer's 1s
  long poll and 0.5s pause between polls, no watchdog. Each handler is built on
  its first message (building one makes AWS clients).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from control_plane.config import Settings
from control_plane.events import Job, JobRegistry
from control_plane.features.analytics.jobs import subscribe_jobs
from control_plane.features.analytics.jobs.analytics_job import AnalyticsJob
from control_plane.features.analytics.jobs.run_categorizer import RunCategorizerJob
from control_plane.features.analytics.services.feature_extraction import (
    process_feature_extraction_only,
)
from control_plane.tenancy import tenant_key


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
    # The data tenant; the extractor's pack lookup by it picks this
    # deployment's own pack.
    tenant_id = tenant_key()
    registry.add(
        Job(
            "extract_features",
            "end_of_call",
            subscribe=lambda bus: subscribe_jobs(
                bus, process_feature_extraction_only, default_tenant=tenant_id
            ),
            # The end-of-call queue's visibility timeout and watchdog today.
            visibility_timeout=360,
            watchdog=True,
        )
    )
    registry.add(
        Job(
            "analytics_job",
            "analytics_job",
            on_other=_BuiltOnFirstMessage(AnalyticsJob),
            raw=True,
            wait_time_seconds=1,
            polling_wait_seconds=0.5,
        )
    )
    registry.add(
        Job(
            "run_categorizer",
            "run_categorizer",
            on_other=_BuiltOnFirstMessage(RunCategorizerJob),
            raw=True,
            wait_time_seconds=1,
            polling_wait_seconds=0.5,
        )
    )
