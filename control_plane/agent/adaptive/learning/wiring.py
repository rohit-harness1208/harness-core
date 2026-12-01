"""The learner as a background job (``events/`` ``JobRegistry``).

The runtime plug calls ``LearningServices.on_run_finished`` after a run; a
deployment sets it to ``bus_publisher(bus)``, which publishes
``RunFinishedForLearning`` on the ``adaptive_learning`` queue. A worker whose
client lists the ``adaptive_learner`` job reads the queue and runs one learner
pass for that user's scope (idempotent and cost-bounded, so redelivery and
bursts are harmless). A client that does not list the job learns nothing; the
queue URL is ``AWS_SQS_ADAPTIVE_LEARNING_QUEUE_URL`` (unset: not consumed).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Optional

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.learner.job import Learner
from control_plane.agent.adaptive.learning.services import RunFinishedHook
from control_plane.events import Event, EventBus, Job, JobRegistry

JOB_NAME = "adaptive_learner"
QUEUE = "adaptive_learning"


@dataclasses.dataclass(frozen=True)
class RunFinishedForLearning(Event):
    """A run of the adaptive agent finished; its log may teach something."""

    name = "adaptive.run_finished_for_learning"
    queue = QUEUE

    tenant_id: str = ""
    user_id: str = ""
    run_id: str = ""


def bus_publisher(bus: EventBus) -> RunFinishedHook:
    """The ``on_run_finished`` hook that hands a finished run to the queue."""

    async def publish(scope: Scope, run_id: str) -> None:
        if scope.user_id:  # a tenant-wide scope has no runs of its own
            await bus.publish(
                RunFinishedForLearning(scope.tenant_id, scope.user_id, run_id)
            )

    return publish


def register_learner_job(
    registry: JobRegistry, learner: Callable[[], Optional[Learner]]
) -> None:
    """Add the job to ``registry``. ``learner()`` is resolved per message (a
    deployment without learning returns None and the message is ignored)."""

    async def handle(event: RunFinishedForLearning) -> None:
        worker = learner()
        if worker is None or not event.tenant_id or not event.user_id:
            return
        await worker.run_pass(Scope(event.tenant_id, event.user_id))

    def subscribe(bus: EventBus) -> None:
        bus.subscribe(RunFinishedForLearning, handle)

    registry.add(
        Job(
            JOB_NAME,
            QUEUE,
            subscribe=subscribe,
            visibility_timeout=900,
            wait_time_seconds=5,
        )
    )


__all__ = [
    "JOB_NAME",
    "QUEUE",
    "RunFinishedForLearning",
    "bus_publisher",
    "register_learner_job",
]
