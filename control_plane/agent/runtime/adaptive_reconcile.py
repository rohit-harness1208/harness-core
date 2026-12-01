"""The ``adaptive_reconcile`` startup job (registered with the worker's
``JobRegistry``; a client lists it in its ``JOBS`` to run it).

It does nothing unless the trust layer is on with ``state_store: db`` (memory
state does not survive a restart, so there is nothing to reconcile).
"""

from __future__ import annotations

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.trust.reconcile import Reconciler, ReconcileReport
from control_plane.agent.runtime.adaptive_wiring import default_services
from control_plane.config import Settings, get_settings
from control_plane.events import Job, JobRegistry

logger = get_logger(__name__)

JOB_NAME = "adaptive_reconcile"


async def reconcile_startup() -> ReconcileReport | None:
    settings = get_settings().adaptive_trust
    if not settings.enabled or settings.state_store != "db":
        logger.info("adaptive_reconcile: trust layer or db state store is off")
        return None
    trust = default_services().trust
    if trust is None:
        return None
    return await Reconciler(
        approvals=trust.approvals,
        guard=trust.guard,
        ledger=trust.ledger,
        clock=trust.clock,
        min_age_ms=settings.reconcile_min_age_seconds * 1000,
    ).run_once()


async def _hook() -> None:
    await reconcile_startup()


def register_jobs(registry: JobRegistry, settings: Settings) -> None:
    registry.add(Job(JOB_NAME, "", startup=_hook))
