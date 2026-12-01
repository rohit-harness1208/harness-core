"""Background handlers: queue messages, scheduled jobs and event subscribers."""

from control_plane.agent import RunCompleted
from control_plane.events import EventBus
from control_plane.features.conversations.jobs.execute_workflow import (
    ExecuteWorkflow,
)
from control_plane.features.conversations.jobs.summarize_run import (
    ConversationSummarizer,
    SummarizeRun,
)


def subscribe_jobs(bus: EventBus, summarizer: ConversationSummarizer) -> None:
    """Subscribe this feature's event handlers."""
    bus.subscribe(RunCompleted, SummarizeRun(summarizer))


__all__ = [
    "ConversationSummarizer",
    "ExecuteWorkflow",
    "SummarizeRun",
    "subscribe_jobs",
]
