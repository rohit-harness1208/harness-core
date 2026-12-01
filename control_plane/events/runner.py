"""Run the queue readers until shutdown, restarting a reader that crashes.

Copy of the run loop of ``processors/app.py`` (``run_processor``,
``main_async``, ``handle_shutdown``, ``_drain_watchdog``, ``main``):

- startup hooks run first; a failing hook is captured and startup continues,
  as ``initialize_seeder`` does;
- each reader runs in its own thread with its own event loop, as each
  processor did (``start_async`` → ``to_thread``), so slow or blocking work in
  one queue's handlers can't hold up another queue;
- a reader that raises restarts with exponential backoff (2, 4, 8, 16s) and
  the error is raised after 5 failures;
- SIGTERM / SIGINT stop every reader after its current message; if the drain
  takes longer than 15 minutes (counted from the signal) the process exits
  hard so the container restarts.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Sequence

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

from control_plane.events.consumer import QueueConsumer
from control_plane.events.registry import StartupHook

logger = get_logger(__name__)

# Max time to wait for in-flight messages to finish, counted from when
# shutdown is signaled (not from process startup).
DRAIN_TIMEOUT_SECONDS = 15 * 60
MAX_RETRIES = 5
BASE_DELAY_SECONDS = 1


class WorkerRunner:
    def __init__(
        self,
        consumers: Sequence[QueueConsumer],
        startup: Sequence[StartupHook] = (),
    ):
        self.consumers = list(consumers)
        self.startup = list(startup)
        # Set by handle_shutdown; the drain watchdog waits on it before it
        # starts counting down.
        self.shutdown_event = asyncio.Event()

    async def run_startup(self) -> None:
        for hook in self.startup:
            try:
                await hook()
            except Exception as e:
                logger.error(f"Worker startup step failed: {e}")
                capture_exception(
                    e,
                    tags={"component": "worker", "stage": "initialization"},
                    extra={"error_message": str(e)},
                )

    async def run_consumer(self, consumer: QueueConsumer) -> None:
        """Run one reader with error handling and automatic restart."""
        name = consumer.queue
        retry_count = 0

        while retry_count < MAX_RETRIES:
            try:
                logger.info(f"Starting consumer: {name}")
                add_breadcrumb(
                    message=f"Consumer {name} starting",
                    category="processor",
                    level="info",
                )

                await asyncio.to_thread(self._run_in_own_loop, consumer)

                # run() returned after stop(): don't restart
                if not consumer._running:
                    logger.info(f"Consumer {name} stopped cleanly — not restarting")
                    break

            except asyncio.CancelledError:
                logger.info(f"Consumer {name} cancelled")
                raise

            except Exception as e:
                retry_count += 1
                delay = BASE_DELAY_SECONDS * (2**retry_count)  # Exponential backoff

                logger.error(
                    f"Consumer {name} failed (attempt {retry_count}/{MAX_RETRIES}): {e}"
                )
                capture_exception(
                    e,
                    tags={
                        "component": "processor",
                        "processor_name": name,
                        "error_type": "processor_failure",
                        "retry_count": str(retry_count),
                    },
                    extra={"error_message": str(e)},
                )

                if retry_count < MAX_RETRIES:
                    logger.info(f"Retrying {name} in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"Consumer {name} exceeded max retries")
                    raise

    @staticmethod
    def _run_in_own_loop(consumer: QueueConsumer) -> None:
        asyncio.run(consumer.run())

    async def run(self) -> None:
        await self.run_startup()

        if not self.consumers:
            logger.error("No consumers configured! Check the client's job list.")
            return

        logger.info(f"Starting {len(self.consumers)} consumers concurrently")
        tasks = [
            asyncio.create_task(self.run_consumer(consumer))
            for consumer in self.consumers
        ]
        # Bounds only the post-shutdown drain window; wrapping gather() in a
        # timeout instead would start counting at startup and kill healthy pods.
        watchdog_task = asyncio.create_task(self.drain_watchdog())

        try:
            # Unbounded on purpose: this spans the whole normal lifetime.
            await asyncio.gather(*tasks)
            logger.info("All consumers have stopped cleanly")
        except asyncio.CancelledError:
            logger.info("Consumers cancelled during shutdown")
        except Exception as e:
            logger.error(f"Fatal error in main loop: {e}")
            capture_exception(
                e,
                tags={"component": "main", "error_type": "fatal_error"},
                extra={"error_message": str(e)},
            )
            raise
        finally:
            watchdog_task.cancel()

    async def drain_watchdog(self) -> None:
        """Force-exit if the graceful drain exceeds DRAIN_TIMEOUT_SECONDS.

        Waits for a shutdown signal first, then counts down: the timeout must
        begin at SIGTERM, not at process startup.
        """
        await self.shutdown_event.wait()
        await asyncio.sleep(DRAIN_TIMEOUT_SECONDS)
        logger.error(
            f"Graceful drain exceeded {DRAIN_TIMEOUT_SECONDS}s — forcing hard exit "
            "so the container actually restarts"
        )
        os._exit(1)

    def handle_shutdown(self, signum, frame) -> None:
        """Stop every reader after its current message (no data loss)."""
        sig_name = signal.Signals(signum).name if signum else str(signum)
        logger.info(
            f"Received {sig_name}, stopping {len(self.consumers)} consumers "
            f"(in-flight messages will finish, up to {DRAIN_TIMEOUT_SECONDS}s)..."
        )
        add_breadcrumb(
            message=f"Received {sig_name}, initiating graceful drain",
            category="service",
            level="info",
        )
        for consumer in self.consumers:
            try:
                consumer.stop()
            except Exception as e:
                logger.warning(f"Error stopping consumer {consumer.queue}: {e}")
        # Starts drain_watchdog's countdown.
        self.shutdown_event.set()
        logger.info(
            "All consumers signalled to stop — waiting for in-flight messages to finish"
        )

    def main(self) -> None:
        """Run until shutdown; exit 1 on a fatal error."""
        signal.signal(signal.SIGTERM, self.handle_shutdown)
        signal.signal(signal.SIGINT, self.handle_shutdown)

        try:
            asyncio.run(self.run())
            logger.info("Worker exited cleanly")
        except KeyboardInterrupt:
            logger.info("Worker stopped by user")
            add_breadcrumb(
                message="Worker stopped by user interrupt",
                category="service",
                level="info",
            )
        except Exception as e:
            logger.error(f"Fatal error: {e}", exc_info=True)
            capture_exception(
                e,
                tags={"component": "main", "error_type": "fatal_error"},
                extra={"error_message": str(e)},
            )
            sys.exit(1)
