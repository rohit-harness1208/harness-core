"""The job registry: every background job, and the queue readers that run them.

Each feature's ``wiring.py`` adds its jobs. The worker asks for the jobs its
client runs (an explicit list in the client pack) and gets one
``QueueConsumer`` per queue. A listed job that isn't registered stops startup;
a registered job the client doesn't list is skipped.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Awaitable, Callable, Iterable, Mapping

from libs.aws.sqs import SQSClient
from libs.logging.logging import get_logger

from control_plane.events.bus import EventBus
from control_plane.events.consumer import OtherHandler, QueueConsumer

logger = get_logger(__name__)

StartupHook = Callable[[], Awaitable[None]]


class DuplicateJob(ValueError):
    """Two jobs were registered under the same name."""


class UnknownJob(LookupError):
    """A client lists a job that no feature registered."""


class QueueConflict(ValueError):
    """Two jobs on one queue both want to handle the non-event messages."""


@dataclasses.dataclass(frozen=True)
class Job:
    """A background job on one logical queue.

    ``subscribe`` adds the job's event handlers to the bus; ``on_other`` takes
    the queue's messages that aren't events. A job has one or both.
    ``watchdog`` restarts the worker when the queue's reader gets stuck.

    ``raw`` hands every message to ``on_other`` without reading the body first
    (no JSON decode, no event match), for queues whose old processor read the
    body itself: a body it can't parse then fails in the handler and is kept
    for retry, as before. A raw job must be alone on its queue.
    ``polling_wait_seconds`` is the pause between polls (the old processors'
    loops differ: some polled again at once).

    ``startup`` makes a job that runs once before the readers start, only for
    clients that list it (``JobRegistry.job_startups``); such a job has no
    queue (``queue=""``) and no reader.
    """

    name: str
    queue: str
    subscribe: Callable[[EventBus], None] | None = None
    on_other: OtherHandler | None = None
    visibility_timeout: int | None = None
    wait_time_seconds: int = 1
    watchdog: bool = False
    raw: bool = False
    polling_wait_seconds: float = 0.5
    startup: StartupHook | None = None


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._startup: list[StartupHook] = []

    def add(self, job: Job) -> None:
        if job.name in self._jobs:
            raise DuplicateJob(f"Job {job.name!r} is already registered")
        self._jobs[job.name] = job

    def add_startup(self, hook: StartupHook) -> None:
        """Run once before the readers start (e.g. load the user seeder)."""
        self._startup.append(hook)

    @property
    def startup(self) -> list[StartupHook]:
        return list(self._startup)

    def job_startups(self, wanted: Iterable[str]) -> list[StartupHook]:
        """The startup hooks of the wanted jobs that have one, in listed order."""
        wanted = list(wanted)
        unknown = [name for name in wanted if name not in self._jobs]
        if unknown:
            raise UnknownJob(f"Jobs {unknown} are listed but not registered")
        return [
            hook
            for hook in (self._jobs[name].startup for name in wanted)
            if hook is not None
        ]

    def names(self) -> list[str]:
        return sorted(self._jobs)

    def consumers(
        self,
        bus: EventBus,
        queue_urls: Mapping[str, str | None],
        wanted: Iterable[str],
        client: SQSClient | None = None,
        watchdog_timeout_seconds: int = 300,
    ) -> list[QueueConsumer]:
        """Subscribe the wanted jobs and build one reader per queue."""
        wanted = list(wanted)
        unknown = [name for name in wanted if name not in self._jobs]
        if unknown:
            raise UnknownJob(
                f"Jobs {unknown} are listed but not registered; "
                f"known: {', '.join(self.names())}"
            )
        for name in self.names():
            if name not in wanted:
                logger.info(f"Job {name!r} is not listed for this client, skipping")

        by_queue: dict[str, list[Job]] = {}
        for name in wanted:
            job = self._jobs[name]
            if not job.queue:  # a startup-only job has no reader
                continue
            by_queue.setdefault(job.queue, []).append(job)

        consumers = []
        for queue, jobs in by_queue.items():
            queue_url = queue_urls.get(queue)
            if not queue_url:
                logger.warning(
                    f"Queue {queue!r} not configured, not starting "
                    f"{', '.join(job.name for job in jobs)}"
                )
                continue
            others = [job for job in jobs if job.on_other is not None]
            if len(others) > 1:
                raise QueueConflict(
                    f"{', '.join(job.name for job in others)} all handle "
                    f"non-event messages on {queue!r}"
                )
            if any(job.raw for job in jobs) and len(jobs) > 1:
                raise QueueConflict(
                    f"{', '.join(job.name for job in jobs)} share {queue!r}, "
                    "but a raw job must be alone on its queue"
                )
            for job in jobs:
                if job.subscribe is not None:
                    job.subscribe(bus)
            timeouts = [j.visibility_timeout for j in jobs if j.visibility_timeout]
            consumers.append(
                QueueConsumer(
                    bus,
                    queue,
                    queue_url,
                    client=client,
                    wait_time_seconds=max(job.wait_time_seconds for job in jobs),
                    visibility_timeout=max(timeouts) if timeouts else None,
                    on_other=others[0].on_other if others else None,
                    raw=any(job.raw for job in jobs),
                    polling_wait_seconds=min(job.polling_wait_seconds for job in jobs),
                    watchdog_timeout_seconds=(
                        watchdog_timeout_seconds
                        if any(job.watchdog for job in jobs)
                        else None
                    ),
                )
            )
        return consumers
