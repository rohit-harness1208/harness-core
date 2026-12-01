"""
Workflow Execution

Runs the agent workflows queued on the workflow-execution SQS queue. Each
message corresponds to a single user query that needs an LLM agent response.

Copied from ``processors/workflow_processors/workflow_execution_processor.py``.
Changes: ``ExecuteWorkflow`` is the queue's raw handler (the worker's queue
reader polls, deletes on return and keeps the message for retry when this
raises, as ``BaseAsyncProcessor`` did, and hands over the body unread, so a
bad body is logged and dropped here as before); it awaits the run instead of
running it on the processor's own loop; the runner is this feature's copy
(moved here from the orchestration feature with the chat-turn runner).
"""

import json
import time

from libs.logging.logging import get_logger
from libs.sentry import add_breadcrumb, capture_exception

logger = get_logger(__name__)


class ExecuteWorkflow:
    """Queue handler that runs decoupled agent workflow executions."""

    async def __call__(self, message: dict) -> None:
        """Deserialise the job payload and run the agent workflow."""
        receive_time = time.time()

        try:
            payload = json.loads(message.get("Body"))

            session_id = payload.get("session_id", "unknown")
            run_id = payload.get("run_id", "unknown")

            sent_at = payload.get("sent_at") or payload.get("enqueued_at")
            if sent_at:
                queue_latency = receive_time - sent_at
                logger.info(
                    f"Workflow queue latency: {queue_latency:.3f}s for session_id: {session_id}"
                )

            if not payload.get("session_id") or not payload.get("run_id"):
                logger.error(
                    "Missing required fields (session_id / run_id) in workflow job",
                    extra={
                        "message_id": message.get("MessageId"),
                        "payload_keys": list(payload.keys()),
                    },
                )
                return

            add_breadcrumb(
                message="Processing workflow execution job",
                category="processor",
                level="info",
                data={"session_id": session_id, "run_id": run_id},
            )

            logger.info(
                f"Starting workflow execution for session_id={session_id} run_id={run_id}"
            )

            execution_start = time.time()
            await self._execute_workflow(payload)
            execution_duration = time.time() - execution_start

            logger.info(
                f"Workflow execution completed in {execution_duration:.2f}s "
                f"for session_id={session_id} run_id={run_id}"
            )

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in workflow job message: {e}")
            capture_exception(
                e,
                tags={
                    "component": "workflow_execution_processor",
                    "error_type": "json_decode",
                },
                extra={
                    "message_body": message.get("Body")[:500],
                    "message_id": message.get("MessageId"),
                },
            )
        except Exception as e:
            session_id = "unknown"
            try:
                session_id = json.loads(message.get("Body")).get(
                    "session_id", "unknown"
                )
            except Exception:
                pass

            logger.error(
                f"Workflow execution failed for session_id={session_id}: {e}",
                exc_info=True,
            )
            capture_exception(
                e,
                tags={
                    "component": "workflow_execution_processor",
                    "error_type": "execution_error",
                },
                extra={
                    "message_id": message.get("MessageId"),
                    "session_id": session_id,
                },
            )
            # Re-raise so the SQS consumer does NOT delete the message —
            # it will become visible again after the visibility timeout and
            # SQS will retry up to max_receive_count before sending to DLQ.
            raise

    @staticmethod
    async def _execute_workflow(payload: dict):
        """Async helper that calls the shared workflow runner."""
        from control_plane.features.conversations.services.chat_turn import (
            run_streaming_execution_with_redis_bus,
        )

        await run_streaming_execution_with_redis_bus(
            session_id=payload["session_id"],
            run_id=payload["run_id"],
            message=payload["message"],
            user_id=payload["user_id"],
            user_email=payload.get("user_email", ""),
            tenant_id=payload.get("tenant_id", ""),
            provider_user_id=payload.get("provider_user_id"),
            session_type=payload.get("session_type"),
            user_role=payload.get("user_role"),
            user_persona=payload.get("user_persona"),
            thread_id=payload.get("thread_id"),
            tam_user_id=payload.get("tam_user_id"),
            options=payload.get("options"),
            client_system_prompt=payload.get("client_system_prompt"),
        )
