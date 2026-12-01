"""
Notification Trigger Processor

Consumes scheduler-dispatched trigger jobs, evaluates behavioral trigger logic,
and enqueues notifications via the existing notification queue path.

Copied from
``processors/notification_trigger_processors/notification_trigger_processor.py``.
Changes: ``EvaluateTriggerJob`` is the trigger queue's handler; the polling
loop and delete come from the worker's queue reader
(``control_plane.events.QueueConsumer``). Its ``__call__`` is the old loop's
per-message body: the received-message log, ``_handle_raw_message`` (its own
Sentry transaction, unchanged), the deleted-message log, and on failure the
same log + Sentry capture; the error is then re-raised so the reader keeps the
message for retry, as the old loop did by not deleting it. The trigger-type
registry and caps are unchanged.
"""

from __future__ import annotations

import asyncio
import json
import time

import sentry_sdk
from libs.aws.sqs import _queue_name_from_url
from libs.data_models.notification.notification_trigger_models import TriggerJobMessage
from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception
from libs.sentry.trace_propagation import extract_sentry_trace_from_sqs_message

from control_plane.features.notifications.domain.data_models import (
    MessageMap,
    NotificationConfig,
    NotificationMethod,
)
from control_plane.features.notifications.services.enqueue import NotificationEnqueue

# NOTE: Testing-only import — meant to be removed after dev validation.
from control_plane.features.notifications.services.triggers.dev_test import (
    DevTestTrigger,
)
from control_plane.features.notifications.services.triggers.inactive_for_days import (
    InactiveForDaysTrigger,
)
from control_plane.features.notifications.services.triggers.preferences import (
    TriggerPreferenceProvider,
)
from control_plane.features.notifications.services.triggers.registry import (
    TriggerRegistry,
)
from control_plane.features.notifications.services.triggers.stores import (
    TRIGGER_EVENT_IDS,
    NotificationHistoryRepository,
    TriggerCandidateRepository,
)
from control_plane.features.notifications.services.triggers.weekly_persona_reminder import (
    WeeklyPersonaReminderTrigger,
)

logger = get_logger(__name__)

DAILY_TRIGGER_CAP = 1
WEEKLY_TRIGGER_CAP = 3


class EvaluateTriggerJob:
    """Evaluates scheduled notification trigger jobs."""

    def __init__(self, queue_url: str | None = None):
        self.queue_url = queue_url

        candidate_repository = TriggerCandidateRepository()
        history_repository = NotificationHistoryRepository()
        preference_provider = TriggerPreferenceProvider()
        self.history_repository = history_repository

        self.notification_enqueue = NotificationEnqueue()
        self.registry = TriggerRegistry(
            [
                InactiveForDaysTrigger(
                    candidate_repository, history_repository, preference_provider
                ),
                WeeklyPersonaReminderTrigger(
                    candidate_repository, history_repository, preference_provider
                ),
                # NOTE: Testing-only trigger — meant to be removed after dev validation.
                DevTestTrigger(candidate_repository, history_repository),
            ]
        )

    async def __call__(self, message: dict) -> None:
        try:
            # DEBUG: capture SQS redelivery signal. ApproximateReceiveCount
            # arrives under message["Attributes"] when requested in receive.
            logger.info(
                "trigger message received: message_id=%s, approximate_receive_count=%s",
                message.get("MessageId"),
                message.get("Attributes", {}).get("ApproximateReceiveCount"),
            )
            await self._handle_raw_message(message)
            # DEBUG: the reader deletes the message after this returns.
            logger.info(
                "trigger message deleted: message_id=%s",
                message.get("MessageId"),
            )
        except Exception as e:
            logger.error(
                "Error processing trigger message %s: %s",
                message.get("MessageId"),
                e,
            )
            capture_exception(
                e,
                tags={
                    "component": "notification_trigger_processor",
                    "error_type": "processing_error",
                },
                extra={"message_id": message.get("MessageId")},
            )
            raise

    async def _handle_raw_message(self, message) -> None:
        # Continue the producer's trace (scheduler) so this processing run links
        # back into the same distributed trace.
        headers = extract_sentry_trace_from_sqs_message(message)
        transaction = sentry_sdk.continue_trace(
            headers, op="queue.process", name=self.__class__.__name__
        )

        with sentry_sdk.start_transaction(transaction) as txn:
            txn.set_data("messaging.system", "aws_sqs")
            txn.set_data(
                "messaging.destination.name", _queue_name_from_url(self.queue_url)
            )
            txn.set_data("messaging.message.id", message.get("MessageId"))

            try:
                receive_time = time.time()
                body = message.get("Body", "")

                raw_payload = json.loads(body)
                payload = TriggerJobMessage.model_validate(raw_payload)
                txn.set_tag("schedule_id", payload.schedule_id)
                txn.set_tag("trigger_type", payload.trigger_type)
                txn.set_tag("event_id", payload.notification.event_id)

                sent_at = raw_payload.get("sent_at")
                if sent_at:
                    latency = receive_time - sent_at
                    txn.set_data("messaging.message.receive.latency", latency)
                    logger.info(
                        "Notification trigger queue latency %.3fs for schedule_id=%s",
                        latency,
                        payload.schedule_id,
                    )

                add_breadcrumb(
                    message="Processing notification trigger job",
                    category="notification_trigger_processor",
                    level="info",
                    data={
                        "schedule_id": payload.schedule_id,
                        "trigger_type": payload.trigger_type,
                        "event_id": payload.notification.event_id,
                    },
                )

                await self._handle_message_async(payload)
                txn.set_status("ok")
            except Exception:
                txn.set_status("internal_error")
                raise

    async def _handle_message_async(self, payload: TriggerJobMessage) -> None:
        trigger = self.registry.get(payload.trigger_type)
        with sentry_sdk.start_span(
            op="notification.trigger.evaluate",
            name=f"evaluate.{payload.trigger_type}",
        ) as evaluate_span:
            evaluate_span.set_data("schedule_id", payload.schedule_id)
            evaluate_span.set_data("trigger_type", payload.trigger_type)
            intents = await trigger.evaluate(payload)
            evaluate_span.set_data("intent_count", len(intents))

        logger.info(
            "Trigger job schedule_id=%s produced %d notification intents",
            payload.schedule_id,
            len(intents),
        )

        enqueued = 0
        skipped_daily_cap = 0
        skipped_weekly_cap = 0
        daily_counts: dict[str, int] = {}
        weekly_counts: dict[str, int] = {}
        for intent in intents:
            if intent.event_id in TRIGGER_EVENT_IDS:
                daily_count = daily_counts.get(intent.user_id)
                if daily_count is None:
                    daily_count = (
                        await self.history_repository.count_trigger_events_for_cadence(
                            intent.user_id,
                            payload.fired_at,
                            payload.timezone,
                            "day",
                        )
                    )
                    daily_counts[intent.user_id] = daily_count
                if daily_count >= DAILY_TRIGGER_CAP:
                    logger.info(
                        "Daily trigger cap (%d) reached for user_id=%s, skipping event_id=%s",
                        DAILY_TRIGGER_CAP,
                        intent.user_id,
                        intent.event_id,
                    )
                    skipped_daily_cap += 1
                    continue

                weekly_count = weekly_counts.get(intent.user_id)
                if weekly_count is None:
                    weekly_count = (
                        await self.history_repository.count_trigger_events_for_cadence(
                            intent.user_id,
                            payload.fired_at,
                            payload.timezone,
                            "iso_week",
                        )
                    )
                    weekly_counts[intent.user_id] = weekly_count
                if weekly_count >= WEEKLY_TRIGGER_CAP:
                    logger.info(
                        "Weekly trigger cap (%d) reached for user_id=%s, skipping event_id=%s",
                        WEEKLY_TRIGGER_CAP,
                        intent.user_id,
                        intent.event_id,
                    )
                    skipped_weekly_cap += 1
                    continue

            await asyncio.to_thread(self._enqueue_notification, payload, intent)
            enqueued += 1
            if intent.event_id in TRIGGER_EVENT_IDS:
                daily_counts[intent.user_id] = daily_counts.get(intent.user_id, 0) + 1
                weekly_counts[intent.user_id] = weekly_counts.get(intent.user_id, 0) + 1

        if skipped_daily_cap or skipped_weekly_cap:
            logger.info(
                "Trigger job schedule_id=%s: enqueued=%d, skipped_daily_cap=%d, skipped_weekly_cap=%d",
                payload.schedule_id,
                enqueued,
                skipped_daily_cap,
                skipped_weekly_cap,
            )

    def _enqueue_notification(self, payload: TriggerJobMessage, intent) -> None:
        event_id = MessageMap(intent.event_id)
        methods = [
            NotificationMethod(method)
            for method in (intent.methods or payload.notification.methods)
        ]
        dedupe_key = intent.references.get("dedupe_key") if intent.references else None

        # DEBUG: log each enqueue with its dedupe_key so duplicate enqueues of the
        # same key across two trigger-message receipts are visible. Logs only.
        logger.info(
            "enqueueing notification: user_id=%s, dedupe_key=%s",
            intent.user_id,
            dedupe_key,
        )

        config = NotificationConfig(
            user_id=intent.user_id,
            event_id=event_id,
            title=intent.title,
            message=intent.message,
            references=intent.references,
            save=True,
            allow_duplicates=False,
            deduplication_id=dedupe_key,
        )
        response = self.notification_enqueue.enqueue(config=config, methods=methods)

        logger.info(
            "Enqueued notification for user_id=%s schedule_id=%s event_id=%s message_id=%s",
            intent.user_id,
            payload.schedule_id,
            intent.event_id,
            response.get("MessageId"),
        )
