import os
import traceback
import uuid
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import HumanMessage

from libs.aws.sqs import create_message_attributes, get_sqs_client
from libs.commons.utils.convert_floats_to_decimal import (
    convert_decimals_to_float,
    convert_floats_to_decimal,
)
from libs.data_models.streaming.streaming_models import WorkflowErrorEvent
from libs.database.run_repository import (
    get_by_session_id_and_run_id as run_repo_get,
)
from libs.database.run_repository import (
    list_by_session_id as run_repo_list_by_session_id,
)
from libs.database.run_repository import (
    upsert_run_from_dynamodb_item as run_repo_upsert,
)
from libs.database.session_repository import (
    get_by_session_id_async as session_repo_get_async,
)
from libs.logging.logging import get_logger
from libs.streaming.streaming_bus_redis import RedisStreamingBus
from libs.utils.text_processing import replace_medical_terms
from libs.workflow.agent import HarnessAgent
from libs.workflow.session_title_generator import generate_and_save_session_title

logger = get_logger(__name__)

streaming_bus = RedisStreamingBus(buffer_size=50)
CONVERSATION_SUMMARY_QUEUE_URL = os.getenv("AWS_SQS_ALL_CONVERSATION_SUMMARY_QUEUE_URL")


def _session_metadata_from_options(options: Optional[dict]) -> dict:
    """Extract the chat-path session metadata the FE sends in ``options.metadata``.

    Smart Routing tools read the rep's device/map location (``latitude`` /
    ``longitude``, or the ``lat`` / ``lng`` aliases) from this dict. Returns an
    empty dict when ``options`` or ``options['metadata']`` is missing or not a
    dict (e.g. a stray string/list) so the no-location path stays graceful
    (never raises downstream).
    """
    metadata = (options or {}).get("metadata")
    return metadata if isinstance(metadata, dict) else {}


async def _create_agent(
    user_id: str,
    provider_user_id: Optional[str],
    session_id: Optional[str] = None,
    session_type: Optional[str] = None,
    user_role: Optional[str] = None,
    thread_id: Optional[str] = None,
    existing_messages: Optional[list] = None,
    run_id: Optional[str] = None,
    user_email: Optional[str] = None,
    user_persona: Optional[str] = None,
    tenant_id: Optional[str] = None,
    source: Optional[str] = None,
    client_system_prompt: Optional[str] = None,
    session_metadata: Optional[dict] = None,
):
    """Create the appropriate agent instance based on source."""
    agent_kwargs = dict(
        session_id=session_id,
        session_type=session_type,
        user_id=user_id,
        provider_user_id=provider_user_id,
        user_role=user_role,
        thread_id=thread_id,
        existing_messages=existing_messages,
        run_id=run_id,
        user_email=user_email,
        user_persona=user_persona,
        tenant_id=tenant_id,
        source=source,
        client_system_prompt=client_system_prompt,
        session_metadata=session_metadata,
    )

    if source == "polaris_hq":
        from libs.workflow.polaris_agent import PolarisAgent

        return PolarisAgent(**agent_kwargs)

    return HarnessAgent(**agent_kwargs)


async def run_streaming_execution_with_redis_bus(
    session_id: str,
    run_id: str,
    message: str,
    user_id: str,
    user_email: str,
    tenant_id: str,
    provider_user_id: Optional[str] = None,
    session_type: Optional[str] = None,
    user_role: Optional[str] = None,
    user_persona: Optional[str] = None,
    thread_id: Optional[str] = None,
    tam_user_id: Optional[str] = None,
    options: Optional[dict] = None,
    client_system_prompt: Optional[str] = None,
):
    """Run the agent workflow and stream events to Redis."""
    del thread_id, tam_user_id

    # Chat-path origin channel for Smart Routing tools: the FE sends the rep's
    # device/map location in options.metadata (same channel as tamUserId). Forward
    # it to the agent as session_metadata; absent/missing keys degrade gracefully.
    session_metadata = _session_metadata_from_options(options)

    # Re-activate execution state (needed for SQS retries after complete_execution cleared it)
    await streaming_bus.start_execution(session_id)

    existing_messages = await _get_session_messages(session_id)

    response_content = None
    try:
        start_event = {
            "event_type": "workflow_start",
            "session_id": session_id,
            "run_id": run_id,
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
        }
        await streaming_bus.handle_session_run_streaming_status(
            session_id, "streaming", run_id
        )
        await streaming_bus.publish(session_id, start_event)

        # Generate session title for brand-new sessions.
        # existing_messages has >= 1 entry because _create_run already saved
        # the initial human message before this function runs.
        if not (options and options.get("skip_generation_title")):
            if len(existing_messages) <= 1:
                messages_for_session_title = await _get_session_messages(session_id)
                await generate_and_save_session_title(
                    session_id, messages_for_session_title
                )

        session_data = await session_repo_get_async(session_id)
        session_source = session_data.get("source") if session_data else None

        agent = await _create_agent(
            user_id=user_id,
            session_id=session_id,
            provider_user_id=provider_user_id,
            session_type=session_type,
            user_role=user_role,
            user_persona=user_persona,
            thread_id=run_id,
            existing_messages=existing_messages,
            run_id=run_id,
            user_email=user_email,
            tenant_id=tenant_id,
            source=session_source,
            client_system_prompt=client_system_prompt,
            session_metadata=session_metadata,
        )

        user_msg = HumanMessage(
            content=message,
            additional_kwargs={
                "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                "message_id": str(uuid.uuid4()),
                "run_id": run_id,
            },
        )

        response_content = await agent.run_with_streaming(
            user_msg, streaming_bus, session_id
        )

        await _update_run(
            session_id=session_id,
            run_id=run_id,
            response=response_content,
            tenant_id=tenant_id,
        )

        complete_event = {
            "event_type": "workflow_complete",
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "session_id": session_id,
            "thread_id": run_id,
            "run_id": run_id,
        }
        await streaming_bus.handle_session_run_streaming_status(
            session_id, "completed", run_id
        )
        await streaming_bus.publish(session_id, complete_event)

    except Exception as e:
        tb_str = traceback.format_exc()
        error_location = traceback.extract_tb(e.__traceback__)[-1]
        error_line = f"{error_location.filename}:{error_location.lineno}"

        logger.error(f"Error in streaming workflow at {error_line}: {e}")
        logger.error(f"Full traceback: {tb_str}")

        error_event = WorkflowErrorEvent(
            error_type=type(e).__name__,
            session_id=session_id,
            run_id=run_id,
            message_id=str(uuid.uuid4()),
            error_message="Error in streaming workflow",
            timestamp=int(datetime.now(timezone.utc).timestamp() * 1000),
        )
        await streaming_bus.handle_session_run_streaming_status(
            session_id, "failed", run_id
        )
        await streaming_bus.publish(session_id, error_event.model_dump())
        raise
    finally:
        await streaming_bus.complete_execution(session_id)

    return response_content


async def _update_run(
    session_id: str,
    run_id: str,
    response: list[dict],
    tenant_id: Optional[str] = None,
) -> None:
    """Update run with final response. Write to Postgres only."""
    current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

    existing_run = run_repo_get(session_id, run_id)
    if existing_run:
        existing_data_response = {"Item": existing_run}
    else:
        existing_data_response = {}

    filtered_messages = []
    for message in response:
        message_data = message.get("data", {})
        additional_kwargs = message_data.get("additional_kwargs", {})
        message_run_id = additional_kwargs.get("runId") or additional_kwargs.get(
            "run_id"
        )

        if message_run_id == run_id:
            message_type = message.get("type")
            if message_type == "human":
                if "content" in message_data:
                    message_data["content"] = replace_medical_terms(
                        message_data["content"], tenant_id=tenant_id
                    )
            elif message_type == "ai":
                content_list = message_data.get("content", [])
                if isinstance(content_list, list):
                    for content_item in content_list:
                        if isinstance(content_item, dict) and "text" in content_item:
                            content_item["text"] = replace_medical_terms(
                                content_item["text"], tenant_id=tenant_id
                            )
            elif message_type == "tool":
                if "content" in message_data:
                    message_data["content"] = replace_medical_terms(
                        message_data["content"], tenant_id=tenant_id
                    )
            filtered_messages.append(message)

    if "Item" in existing_data_response:
        dynamodb_compatible_messages = convert_floats_to_decimal(filtered_messages)
        current_data = existing_data_response["Item"]["data"]
        existing_messages = current_data.get("messages", [])

        ai_messages = [
            msg for msg in dynamodb_compatible_messages if msg.get("type") != "human"
        ]

        if ai_messages:
            for msg in ai_messages:
                # Session history shows each message's own time; anything the
                # agent did not stamp gets the run's completion time.
                msg.setdefault("data", {}).setdefault(
                    "additional_kwargs", {}
                ).setdefault("timestamp", current_time)
                if (
                    msg.get("type") == "ai"
                    and "data" in msg
                    and "additional_kwargs" in msg["data"]
                    and "structured_data" in msg["data"]["additional_kwargs"]
                ):
                    structured_data = msg["data"]["additional_kwargs"][
                        "structured_data"
                    ]
                    msg["data"]["additional_kwargs"]["structured_data"] = (
                        convert_floats_to_decimal(structured_data)
                    )

        current_data["messages"] = existing_messages + ai_messages
        current_data["status"] = "completed"
        item_from = existing_data_response["Item"]
        full_item = {
            "sessionId": session_id,
            "runId": run_id,
            "userId": item_from.get("userId"),
            "createdAt": item_from.get("createdAt"),
            "updatedAt": current_time,
            "version": (item_from.get("version") or 1) + 1,
            "status": "completed",
            "data": current_data,
            "deviceMetadata": item_from.get("deviceMetadata"),
            "entityType": "RUN",
            "externalVoiceToolCallId": item_from.get("externalVoiceToolCallId")
            or item_from.get("vapiToolCallId"),
            "sessionDuration": item_from.get("sessionDuration"),
        }
        try:
            run_repo_upsert(full_item)
        except Exception as pg_err:
            logger.warning("PG run upsert after update failed: %s", pg_err)
            raise

        await _publish_to_conversation_summary_queue(session_id, run_id)
        await streaming_bus.remove_session_run_from_redis(session_id, run_id)


async def _publish_to_conversation_summary_queue(session_id: str, run_id: str) -> None:
    """Publish session and run data to SQS queue for conversation summary processing."""
    if not CONVERSATION_SUMMARY_QUEUE_URL:
        logger.warning(
            "AWS_SQS_ALL_CONVERSATION_SUMMARY_QUEUE_URL not configured, skipping SQS publish"
        )
        return

    try:
        message_body = {
            "sessionId": session_id,
            "runId": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": "run_completed",
        }

        message_attributes = create_message_attributes(
            event_type="run_completed",
            session_id=session_id,
            run_id=run_id,
            processed_at=datetime.now(timezone.utc),
        )

        await get_sqs_client().send_message(
            queue_url=CONVERSATION_SUMMARY_QUEUE_URL,
            message_body=message_body,
            message_attributes=message_attributes,
        )

        logger.debug(
            "Successfully published run completion to conversation summary queue",
            extra={
                "session_id": session_id,
                "run_id": run_id,
                "message_id": f"{session_id}{run_id}",
                "queue_url": CONVERSATION_SUMMARY_QUEUE_URL,
            },
        )

    except Exception as e:
        logger.error(
            f"Failed to publish to conversation summary queue: {e}",
            extra={
                "session_id": session_id,
                "run_id": run_id,
                "queue_url": CONVERSATION_SUMMARY_QUEUE_URL,
                "error": str(e),
            },
        )


def _remove_tool_messages_and_calls(json_safe_messages):
    """Remove tool messages and tool_calls from AI messages to prevent OpenAI API errors."""
    filtered_messages = []

    for msg in json_safe_messages:
        msg_type = msg.get("type")

        if msg_type == "tool":
            continue
        if msg_type == "ai":
            msg_copy = msg.copy()
            if "data" in msg_copy:
                data_copy = msg_copy["data"].copy()
                data_copy.pop("tool_calls", None)

                if "content" in data_copy and isinstance(data_copy["content"], list):
                    original_content = data_copy["content"]
                    filtered_content = [
                        c for c in original_content if c.get("type") != "function_call"
                    ]
                    data_copy["content"] = filtered_content

                msg_copy["data"] = data_copy

            filtered_messages.append(msg_copy)
        else:
            filtered_messages.append(msg)

    return filtered_messages


async def _get_session_messages(session_id: str) -> list:
    """Retrieve all messages for a session from all runs (read from PG)."""
    items = run_repo_list_by_session_id(session_id)

    all_messages = []
    for item in items:
        messages = item.get("data", {}).get("messages", [])
        json_safe_messages = convert_decimals_to_float(messages)
        run_type = item.get("data", {}).get("run_type", "")
        existing_messages = json_safe_messages
        if run_type == "voice":
            existing_messages = _remove_tool_messages_and_calls(json_safe_messages)
        all_messages.extend(existing_messages)

    return all_messages
