"""Write the session conversation summary after each run.

Copy of ``SessionConversationSummaryProcessor.handle_message``
(processors/workflow_processors/session_conversation_summary_processor.py),
minus the SQS parts (JSON decoding, message id, queue latency), which belong
to the worker that reads the queue.
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

from control_plane.agent import RunCompleted

logger = get_logger(__name__)


class ConversationSummarizer(Protocol):
    """Generates and saves a session's conversation summary (the tenant workflow
    provider today)."""

    def generate_and_save_session_conversation_summary(
        self, session_id: str, run_id: str
    ) -> None: ...


class SummarizeRun:
    """Subscriber to ``RunCompleted``.

    Errors are logged, captured and swallowed, as today, so a failed summary
    is not retried.
    """

    def __init__(self, summarizer: ConversationSummarizer):
        self._summarizer = summarizer

    async def __call__(self, event: RunCompleted) -> None:
        session_id = event.session_id
        run_id = event.run_id
        event_type = event.name

        try:
            if not session_id or not run_id:
                logger.error(
                    "Missing required fields in message",
                    extra={
                        "session_id": session_id,
                        "run_id": run_id,
                        "event_type": event_type,
                    },
                )
                return

            logger.info(
                "Processing session conversation summary for run completion",
                extra={
                    "session_id": session_id,
                    "run_id": run_id,
                    "event_type": event_type,
                },
            )

            add_breadcrumb(
                message="Processing session conversation summary",
                category="processor",
                level="info",
                data={
                    "session_id": session_id,
                    "run_id": run_id,
                    "event_type": event_type,
                },
            )

            summary_start = time.time()
            # In a thread, as the old processor ran it: the summarizer blocks,
            # and other queue consumers share this event loop.
            await asyncio.to_thread(
                self._summarizer.generate_and_save_session_conversation_summary,
                session_id,
                run_id,
            )
            summary_duration = time.time() - summary_start
            logger.info(
                f"Summary generation time: {summary_duration:.3f}s "
                f"for session_id: {session_id}"
            )

            logger.info(
                "Successfully processed session conversation summary "
                f"session_id: {session_id} and run_id: {run_id}",
            )

        except Exception as e:
            logger.error(
                "Failed to process session conversation summary for "
                f"session_id: {session_id}: {e}",
                exc_info=True,
            )
            capture_exception(
                e,
                tags={
                    "component": "session_conversation_summary_processor",
                    "error_type": "processing_error",
                },
                extra={"session_id": session_id},
            )
            # Don't raise, as today: the message is deleted rather than
            # reprocessed. The error is already logged and captured in Sentry.
