"""APScheduler lifecycle: load the schedule file, fire each schedule's trigger job.

Copied from ``scheduler/service.py``; unchanged apart from imports.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from libs.data_models.notification.notification_trigger_models import (
    TriggerScheduleDefinition,
)
from libs.logging.logging import get_logger

from control_plane.features.notifications.jobs.schedules.config import SchedulerSettings
from control_plane.features.notifications.jobs.schedules.dispatcher import (
    TriggerJobDispatcher,
)
from control_plane.features.notifications.jobs.schedules.schedule_store import (
    JsonScheduleStore,
)

logger = get_logger(__name__)

_SYNC_JOB_ID = "__schedule_sync__"


class SchedulerService:
    """Owns APScheduler lifecycle and schedule synchronization."""

    def __init__(self, settings: SchedulerSettings):
        self.settings = settings
        self.schedule_store = JsonScheduleStore(settings.definitions_file)
        self.dispatcher = TriggerJobDispatcher(settings.trigger_queue_url)
        self.scheduler = AsyncIOScheduler(
            timezone=ZoneInfo(settings.default_timezone),
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                "misfire_grace_time": settings.job_misfire_grace_seconds,
            },
        )
        self._active_schedule_ids: set[str] = set()

    async def start(self) -> None:
        await self.sync_schedules()
        self.scheduler.start()

        if self.settings.reload_seconds > 0:
            self.scheduler.add_job(
                self.sync_schedules,
                "interval",
                seconds=self.settings.reload_seconds,
                id=_SYNC_JOB_ID,
                replace_existing=True,
            )

        logger.info(
            "Scheduler started with %d active schedules",
            len(self._active_schedule_ids),
        )

    async def stop(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped")

    async def sync_schedules(self) -> None:
        catalog = self.schedule_store.load()
        active_ids: set[str] = set()

        for schedule in catalog.schedules:
            if not schedule.enabled:
                continue

            self._upsert_schedule(schedule)
            active_ids.add(schedule.schedule_id)

        existing_ids = {
            job.id for job in self.scheduler.get_jobs() if job.id != _SYNC_JOB_ID
        }
        for job_id in existing_ids - active_ids:
            self.scheduler.remove_job(job_id)
            logger.info("Removed inactive schedule job %s", job_id)

        self._active_schedule_ids = active_ids
        logger.info("Synchronized %d active trigger schedules", len(active_ids))

    def get_status(self) -> dict:
        return {
            "status": "ok",
            "default_timezone": self.settings.default_timezone,
            "schedule_count": len(self._active_schedule_ids),
            "schedules": sorted(self._active_schedule_ids),
            "definitions_file": str(self.settings.definitions_file),
        }

    def _upsert_schedule(self, schedule: TriggerScheduleDefinition) -> None:
        timezone_name = schedule.timezone or self.settings.default_timezone
        trigger = CronTrigger(
            timezone=ZoneInfo(timezone_name),
            **schedule.cron.as_kwargs(),
        )

        existing_job = self.scheduler.get_job(schedule.schedule_id)
        if existing_job is not None:
            self.scheduler.remove_job(schedule.schedule_id)

        self.scheduler.add_job(
            self.dispatcher.dispatch_schedule,
            trigger=trigger,
            id=schedule.schedule_id,
            replace_existing=True,
            kwargs={"schedule": schedule},
            name=schedule.schedule_id,
        )
