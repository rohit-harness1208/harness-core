"""Send one scheduled trigger job to the notification trigger queue.

Copied from ``scheduler/dispatcher.py``; unchanged apart from imports.
"""

from __future__ import annotations

from datetime import datetime, timezone

import sentry_sdk
from libs.aws.sqs import (
    _queue_name_from_url,
    create_message_attributes,
    get_sqs_client,
)
from libs.data_models.notification.notification_trigger_models import (
    TriggerJobMessage,
    TriggerScheduleDefinition,
)
from libs.logging.logging import get_logger

logger = get_logger(__name__)


class TriggerJobDispatcher:
    """Dispatches scheduled trigger jobs onto SQS."""

    def __init__(self, queue_url: str):
        self.queue_url = queue_url
        self.sqs_client = get_sqs_client()

    async def dispatch_schedule(self, schedule: TriggerScheduleDefinition) -> None:
        # Root transaction for the scheduled job. SQSClient.send_message injects
        # sentry-trace / baggage and opens a queue.publish span under this txn so
        # the trigger-queue consumer can continue the same distributed trace.
        with sentry_sdk.start_transaction(
            op="task",
            name=f"scheduler.dispatch_trigger_job.{schedule.schedule_id}",
        ) as txn:
            txn.set_tag("schedule_id", schedule.schedule_id)
            txn.set_tag("trigger_type", schedule.trigger_type)
            txn.set_tag("event_id", schedule.notification.event_id)
            txn.set_data("messaging.system", "aws_sqs")
            txn.set_data(
                "messaging.destination.name", _queue_name_from_url(self.queue_url)
            )

            try:
                fired_at = datetime.now(timezone.utc)
                message = TriggerJobMessage(
                    schedule_id=schedule.schedule_id,
                    trigger_type=schedule.trigger_type,
                    fired_at=fired_at,
                    timezone=schedule.timezone,
                    notification=schedule.notification,
                    params=schedule.params,
                    preference_key=schedule.preference_key,
                    tenant_name=schedule.tenant_name,
                )

                attributes = create_message_attributes(
                    event_type="notification_trigger_job",
                    schedule_id=schedule.schedule_id,
                    trigger_type=schedule.trigger_type,
                    event_id=schedule.notification.event_id,
                    fired_at=fired_at,
                )

                response = await self.sqs_client.send_message(
                    queue_url=self.queue_url,
                    message_body=message.model_dump(mode="json"),
                    message_attributes=attributes,
                )
                txn.set_data("messaging.message.id", response.get("MessageId"))
                txn.set_status("ok")

                logger.info(
                    "Dispatched trigger job schedule_id=%s trigger_type=%s event_id=%s",
                    schedule.schedule_id,
                    schedule.trigger_type,
                    schedule.notification.event_id,
                )
            except Exception:
                txn.set_status("internal_error")
                raise
