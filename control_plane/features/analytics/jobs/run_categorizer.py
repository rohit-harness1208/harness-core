#!/usr/bin/env python3
"""
Run Categorizer Processor

Processes SQS messages from EventBridge to trigger daily run categorization.
This processor acts as a bridge between the scheduled EventBridge rule and
the daily run categorizer logic.

Copied from ``processors/analytics_processors/run_categorizer_processor.py``.
Changes: ``RunCategorizerJob`` is the queue's handler (the worker's reader
polls and deletes, keeping a failed message for retry, as
``BaseAsyncProcessor`` did; the job is registered ``raw`` so the body reaches
it unread and a bad body fails here, as before). The old processor ran on its
own thread; the work runs in a worker thread (``asyncio.to_thread``) so the
shared event loop keeps serving the other queues. Messages are the raw SQS
dicts (``Body``, ``MessageId``). The region is Settings ``aws.region``.
"""

import asyncio
import json
from typing import Any, Dict

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception
from libs.sentry.crons import cron_monitor

from control_plane.config import get_settings
from control_plane.features.analytics.services.run_categorizer import (
    DailyRunCategorizer,
)

logger = get_logger(__name__)


class RunCategorizerJob:
    """
    Processes EventBridge-triggered messages for daily run categorization.

    Expected message format from EventBridge:
    {
        "job_type": "daily_run_categorization",
        "timestamp": "2025-11-23T23:57:00Z",
        "environment": "dev/staging/prod",
        "source": "eventbridge.daily.trigger",
        "process_all_users": true
    }
    """

    def __init__(self, region: str | None = None):
        self.region = region or get_settings().aws.region

        logger.info("Initialized Run Categorizer Processor")

    async def __call__(self, message: dict) -> None:
        await asyncio.to_thread(self.handle_message, message)

    def handle_message(self, message: dict):
        """Process a run categorization job under a Sentry cron monitor."""
        with cron_monitor("daily-run-categorization"):
            self._handle_message(message)

    def _handle_message(self, message: dict):
        """Process a run categorization job message from EventBridge."""
        try:
            # Parse the message
            message_data = json.loads(message.get("Body", ""))
            job_type = message_data.get("job_type")
            timestamp = message_data.get("timestamp")
            environment = message_data.get("environment", "unknown")
            source = message_data.get("source", "unknown")

            add_breadcrumb(
                message=f"Processing run categorization job: {job_type}",
                category="run_categorizer_processor",
                level="info",
                data={
                    "timestamp": timestamp,
                    "environment": environment,
                    "source": source,
                    "message_id": message.get("MessageId"),
                },
            )

            logger.info(
                f"Processing run categorization job: {job_type} from {source} at {timestamp}"
            )

            if job_type == "daily_run_categorization":
                success = self._run_daily_categorization(message_data)
            else:
                logger.warning(f"Unknown job type: {job_type}")
                return

            if success:
                logger.info(f"Run categorization job {job_type} completed successfully")
                add_breadcrumb(
                    message="Run categorization job completed successfully",
                    category="run_categorizer_processor",
                    level="info",
                    data={"job_type": job_type},
                )
            else:
                logger.error(f"Run categorization job {job_type} failed")
                raise Exception(f"Run categorization job {job_type} failed")

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse run categorization message: {e}")
            capture_exception(
                e,
                tags={
                    "component": "run_categorizer_processor",
                    "error_type": "json_decode_error",
                },
                extra={"message_body": message.get("Body", "")},
            )
            raise

        except Exception as e:
            logger.error(f"Error processing run categorization message: {e}")
            capture_exception(
                e,
                tags={
                    "component": "run_categorizer_processor",
                    "error_type": "processing_error",
                },
                extra={"message_body": message.get("Body", "")},
            )
            raise

    def _run_daily_categorization(self, message_data: Dict[str, Any]) -> bool:
        """Run the daily run categorization process."""
        try:
            timestamp = message_data.get("timestamp")
            environment = message_data.get("environment", "unknown")

            logger.info(
                f"Starting daily run categorization process for environment: {environment}"
            )

            add_breadcrumb(
                message="Starting daily run categorization",
                category="run_categorizer_processor",
                level="info",
                data={
                    "timestamp": timestamp,
                    "environment": environment,
                    "process_all_users": True,
                },
            )

            # Initialize and run the daily categorizer
            categorizer = DailyRunCategorizer(region=self.region)
            s3_url = categorizer.process_daily_runs_categorization(target_user_ids=None)

            if s3_url:
                logger.info("Daily run categorization completed successfully")
                logger.info(f"Results uploaded to: {s3_url}")

                add_breadcrumb(
                    message="Daily run categorization completed successfully",
                    category="run_categorizer_processor",
                    level="info",
                    data={"s3_url": s3_url, "environment": environment},
                )
                return True
            else:
                logger.warning(
                    "Daily run categorization completed but no data was processed"
                )
                add_breadcrumb(
                    message="No data processed in daily categorization",
                    category="run_categorizer_processor",
                    level="warning",
                    data={"environment": environment},
                )
                return True  # Still consider this successful (no data to process)

        except Exception as e:
            logger.error(f"Error running daily categorization: {e}")
            capture_exception(
                e,
                tags={
                    "component": "run_categorizer_processor",
                    "error_type": "categorization_error",
                },
                extra={
                    "message_data": message_data,
                    "environment": message_data.get("environment"),
                    "timestamp": message_data.get("timestamp"),
                },
            )
            return False
