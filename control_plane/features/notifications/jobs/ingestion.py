"""
External Notification Ingestion

Triggered once daily by a dedicated SQS message. Reads today's alert records
from the client's external notification table in chunks and enqueues each row
as an individual notification message to the standard notification SQS queue
(AWS_SQS_NOTIFICATION_QUEUE_URL).

Expected trigger message body (any JSON — content is ignored):
    {"trigger": "daily_notification_ingestion"}

Each row is mapped to the simplified notification payload format:
    {
        "user_id":  "<row.user_id>",
        "title":    "<row.header>",
        "message":  "<row.body>",
        "channels": ["push", "in_app"],
        "event_id": "custom.notification"
    }

Copied from
``processors/notification_processors/external_notification_ingestion_processor.py``.
Changes: ``IngestExternalNotifications`` is the queue's handler (the worker's
queue reader polls, deletes and keeps failed messages for retry, as
``BaseAsyncProcessor`` did); it awaits the ingestion instead of running it on
the processor's own loop. The notification queue URL comes from Settings
(``events.notification_queue_url``).
"""

from libs.aws.sqs import get_sqs_client
from libs.logging.logging import get_logger
from libs.sentry.crons import cron_monitor

from control_plane.config import get_settings
from control_plane.features.notifications.repositories.external_notifications import (
    fetch_todays_records,
)

logger = get_logger(__name__)

_CHUNK_SIZE = 100


class IngestExternalNotifications:
    """
    Handler for the daily trigger: ingests today's external notification
    records and fans them out to the notification queue.
    """

    async def __call__(self, message: dict) -> None:
        """Process a daily trigger message by ingesting all of today's records."""
        with cron_monitor("ext-notification-ingestion"):
            try:
                logger.info("[ext_notification_ingestion] Daily trigger received")
                await self._ingest_todays_notifications()
            except Exception as e:
                logger.error(
                    "[ext_notification_ingestion] Failed to ingest notifications: %s", e
                )
                raise

    async def _ingest_todays_notifications(self):
        notification_queue_url = get_settings().events.notification_queue_url
        if not notification_queue_url:
            logger.warning(
                "[ext_notification_ingestion] AWS_SQS_NOTIFICATION_QUEUE_URL not set — skipping"
            )
            return

        sqs = get_sqs_client()
        offset = 0
        total_enqueued = 0
        total_skipped = 0

        while True:
            records = fetch_todays_records(chunk_size=_CHUNK_SIZE, offset=offset)
            if not records:
                break

            for record in records:
                user_id = record.get("user_id")
                header = record.get("header") or ""
                body = record.get("body") or ""

                if not user_id:
                    logger.debug(
                        "[ext_notification_ingestion] Skipping record %s — no user_id",
                        record.get("id"),
                    )
                    total_skipped += 1
                    continue

                payload = {
                    "user_id": user_id,
                    "title": header,
                    "message": body,
                    "channels": ["push", "in_app"],
                    "event_id": "custom.notification",
                }

                try:
                    await sqs.send_message(
                        queue_url=notification_queue_url,
                        message_body=payload,
                    )
                    total_enqueued += 1
                except Exception as send_err:
                    logger.error(
                        "[ext_notification_ingestion] Failed to enqueue record %s for user %s: %s",
                        record.get("id"),
                        user_id,
                        send_err,
                    )
                    total_skipped += 1

            # If we got a full chunk, there may be more records
            if len(records) < _CHUNK_SIZE:
                break
            offset += _CHUNK_SIZE

        logger.info(
            "[ext_notification_ingestion] Ingestion complete — enqueued=%d skipped=%d",
            total_enqueued,
            total_skipped,
        )
