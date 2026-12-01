"""The scheduler service's HTTP app: start/stop the scheduler, two status routes.

Copied from ``scheduler/main.py`` (its FastAPI part; the process start-up is in
``entrypoints/scheduler.py``). Same app title, routes (``GET /`` and
``GET /health``) and lifespan: start the scheduler, then on shutdown stop it
and flush Langfuse. Changes: the scheduler's settings come from Settings
(``SchedulerSettings.from_settings``), built when the app is created, as the
old module built them at import (a missing trigger queue still fails start-up).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from control_plane.config import get_settings
from control_plane.features.notifications import SchedulerService, SchedulerSettings


def create_scheduler_app(service: SchedulerService | None = None) -> FastAPI:
    if service is None:
        service = SchedulerService(SchedulerSettings.from_settings(get_settings()))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await service.start()
        try:
            yield
        finally:
            await service.stop()
            from libs.workflow.langfuse_client import flush_langfuse

            flush_langfuse()

    app = FastAPI(title="Scheduler", lifespan=lifespan)

    @app.get("/")
    async def root() -> dict:
        return {"service": "scheduler", "status": "ok"}

    @app.get("/health")
    async def health() -> dict:
        return service.get_status()

    return app
