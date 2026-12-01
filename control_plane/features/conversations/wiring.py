"""Build the conversations feature's real objects and register its jobs.

Until the summary code moves into this feature, the real work comes from the
client's session workflow (its pack's ``SessionWorkflow``).
"""

from __future__ import annotations

from libs.logging.logging import get_logger
from libs.sentry import capture_exception

from control_plane.config import Settings
from control_plane.events import Job, JobRegistry
from control_plane.features.conversations.extension_points import SessionWorkflow
from control_plane.features.conversations.jobs import ExecuteWorkflow, subscribe_jobs
from control_plane.tenancy import client_extensions, client_user_directory

logger = get_logger(__name__)


def _session_workflow(tenant_id: str) -> SessionWorkflow:
    """The tenant's session workflow (titles, summaries), from its pack."""
    return client_extensions(tenant_id).get(SessionWorkflow)


class TenantSummarizer:
    """The tenant's workflow provider, looked up on every call as the old
    summary processor does."""

    def __init__(self, tenant_id: str):
        self._tenant_id = tenant_id

    def generate_and_save_session_conversation_summary(
        self, session_id: str, run_id: str
    ) -> None:
        workflow = _session_workflow(self._tenant_id)
        workflow.generate_and_save_session_conversation_summary(session_id, run_id)


async def load_user_seeder(tenant_id: str) -> None:
    """Copy of ``initialize_seeder`` (processors/app.py): some clients' summaries
    read the TAM name from the seeder."""
    try:
        if tenant_id:
            await client_user_directory(tenant_id).load()
        logger.info("TAM seeder initialized successfully in processors")
    except Exception as e:
        logger.error(f"Failed to initialize TAM seeder: {e}")
        capture_exception(
            e,
            tags={"component": "tam_seeder", "stage": "initialization"},
            extra={"error_message": str(e)},
        )


def register_jobs(registry: JobRegistry, settings: Settings) -> None:
    tenant_id = settings.deployment.tenant_name
    summarizer = TenantSummarizer(tenant_id)
    registry.add(
        Job(
            "summarize_run",
            "conversation_summary",
            subscribe=lambda bus: subscribe_jobs(bus, summarizer),
        )
    )
    registry.add_startup(lambda: load_user_seeder(tenant_id))
    registry.add(
        Job(
            "execute_workflow",
            "workflow_execution",
            on_other=ExecuteWorkflow(),
            # The old processor read the body itself (BaseAsyncProcessor, default
            # 1s long poll, 0.5s between polls, no watchdog). Was the orchestration
            # feature's job; the chat-turn runner lives here now.
            raw=True,
        )
    )
