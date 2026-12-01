"""Start the queue worker. No logic: build the bus, register every feature's
jobs, run the jobs this client lists (control_plane.clients.<tenant>.worker)."""

from importlib import import_module

import dotenv
from libs.logging.logging import setup_logging
from libs.sentry import setup_sentry
from libs.workflow.langfuse_client import flush_langfuse, setup_langfuse

from control_plane.agent.kernel import current_kernel
from control_plane.config import get_settings
from control_plane.events import EventBus, JobRegistry, SqsTransport, WorkerRunner
from control_plane.tenancy import get_tenant_context
from control_plane.tenancy.services.packs import pack_location

# Imported only once .env is loaded: the old code they reach reads the
# environment at import time.
WIRINGS = (
    "control_plane.features.conversations.wiring",
    "control_plane.features.analytics.wiring",
    "control_plane.features.voice.wiring",
    "control_plane.features.notifications.wiring",
    "control_plane.agent.runtime.adaptive_reconcile",
)


def build_worker() -> WorkerRunner:
    settings = get_settings()
    # The agent's plugins (config.yaml names): an unknown one fails here.
    current_kernel().check()
    bus = EventBus(SqsTransport.from_settings(settings.events))
    registry = JobRegistry()
    for wiring in WIRINGS:
        import_module(wiring).register_jobs(registry, settings)
    # The pack's worker.py lists its jobs; a config-only pack lists them in
    # config.yaml (`jobs:`), which is empty (quiet) unless set.
    tenant = settings.deployment.tenant_name
    location = pack_location(tenant)
    package = location.package if location else f"control_plane.clients.{tenant}"
    try:
        jobs = import_module(f"{package}.worker").JOBS
    except ModuleNotFoundError as exc:
        # an unknown client still stops startup; a known pack without a
        # worker.py takes its jobs from config.yaml
        if location is None or exc.name not in (package, f"{package}.worker"):
            raise
        jobs = get_tenant_context().config.jobs
    consumers = registry.consumers(
        bus,
        settings.events.queue_urls(),
        jobs,
        watchdog_timeout_seconds=settings.events.watchdog_timeout_seconds,
    )
    return WorkerRunner(consumers, [*registry.startup, *registry.job_startups(jobs)])


def main() -> None:
    # As processors/app.py does: tenant images ship their settings in .env.
    dotenv.load_dotenv()
    setup_logging()
    setup_sentry()
    setup_langfuse()
    try:
        build_worker().main()
    finally:
        flush_langfuse()


if __name__ == "__main__":
    main()
