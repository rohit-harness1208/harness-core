"""
Sentry Crons helpers for monitoring scheduled (recurring) processor jobs.

Scheduled processors are triggered by EventBridge or the APScheduler-based
scheduler service. Wrapping their execution with cron check-ins lets Sentry
alert when a job is missed (didn't run when expected), times out (exceeds its
max runtime), or fails. Unlike the queue.process transactions, this tracks the
*schedule* health rather than a single message's trace.
"""

import contextlib
import time
from typing import Iterator

from libs.logging.logging import get_logger

logger = get_logger(__name__)


@contextlib.contextmanager
def cron_monitor(monitor_slug: str) -> Iterator[None]:
    """Report Sentry cron check-ins around a scheduled job execution.

    Sends an ``in_progress`` check-in on entry and a terminal ``ok`` / ``error``
    check-in (with duration) on exit. Designed to wrap the body of an SQS
    message handler for a scheduled job. Never raises on its own behalf: if the
    Sentry crons API is unavailable the wrapped code still runs normally.

    Args:
        monitor_slug: The Sentry monitor slug (created/upserted on first run).
    """
    try:
        from sentry_sdk.crons import capture_checkin
        from sentry_sdk.crons.consts import MonitorStatus
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Sentry crons API unavailable, skipping check-in: %s", e)
        yield
        return

    check_in_id = None
    try:
        check_in_id = capture_checkin(
            monitor_slug=monitor_slug, status=MonitorStatus.IN_PROGRESS
        )
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Failed to send in_progress check-in for %s: %s", monitor_slug, e)

    start = time.time()
    try:
        yield
    except Exception:
        _safe_terminal_checkin(
            monitor_slug, check_in_id, MonitorStatus.ERROR, time.time() - start
        )
        raise
    else:
        _safe_terminal_checkin(
            monitor_slug, check_in_id, MonitorStatus.OK, time.time() - start
        )


def _safe_terminal_checkin(monitor_slug, check_in_id, status, duration) -> None:
    """Send a terminal check-in, swallowing any errors from the crons API."""
    try:
        from sentry_sdk.crons import capture_checkin

        capture_checkin(
            monitor_slug=monitor_slug,
            check_in_id=check_in_id,
            status=status,
            duration=duration,
        )
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("Failed to send terminal check-in for %s: %s", monitor_slug, e)
