"""Start a chat turn: check the caller, create the session and run, queue or
run the agent; read stream status and history.

Copied from ``workflow/services/workflow.py``. Changes: refusals are
``WorkflowRequestError`` (same status and detail; the routes answer with the
same ``HTTPException``); sessions and runs go through ``Conversations``;
``User`` / roles are the auth copies; Settings instead of env reads; the
stream is the agent harness's session store (``chat_turn.session_store``);
the refresh log is read through analytics.
"""

import traceback
import uuid
from datetime import datetime, timezone
from typing import Optional

from libs.aws.sqs import publish_workflow_job
from libs.commons.utils.convert_floats_to_decimal import convert_floats_to_decimal
from libs.data_models.streaming.streaming_models import StreamingStatusResponse
from libs.data_models.workflow.workflow_models import DATA_SOURCE_MAPPING
from libs.logging.logging import get_logger
from user_agents import parse

from control_plane.auth import Role as BASE_APPLICATION_ROLES
from control_plane.auth import User
from control_plane.config import get_settings
from control_plane.features.conversations.domain.errors import WorkflowRequestError
from control_plane.features.conversations.services.chat_turn import (
    run_streaming_execution_with_redis_bus,
    session_store,
)
from control_plane.tenancy import client_user_directory, tenant_key

logger = get_logger(__name__)


def _stream_base() -> str:
    domain = get_settings().orchestration.api_domain_name.rstrip("/")
    return f"https://{domain}" if domain else ""


def _stream_url(session_id: str, run_id: str) -> str:
    base = _stream_base() or ""  # noqa: F841 - unused, as before
    return f"/workflow/stream/{session_id}"


def _conversations():
    from control_plane.features.conversations import Conversations

    return Conversations()


async def session_repo_get_async(session_id: str) -> Optional[dict]:
    return await _conversations().get_session_row(session_id)


async def session_repo_upsert_async(item: dict) -> bool:
    return await _conversations().upsert_session(item)


def run_repo_upsert(item: dict) -> bool:
    return _conversations().upsert_run(item)


class WorkflowService:
    @staticmethod
    async def execute_streaming(
        message: str,
        user_id: str,
        session_id: Optional[str] = None,
        session_type: Optional[str] = None,
        user_role: Optional[str] = None,
        thread_id: Optional[str] = None,
        run_synchronously: bool = False,
        options: Optional[dict] = None,
        tam_user_id: Optional[str] = None,
        user_agent: Optional[str] = None,
        source: Optional[str] = None,
        user: Optional[User] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        pre_selected_context: Optional[dict] = None,
        design_system: Optional[dict] = None,
    ) -> StreamingStatusResponse:
        """Validate inputs, create session/run in Postgres, and enqueue the job.

        For ``run_synchronously=True`` (used by VAPI tool-call flow) execution
        still happens in-process so that the HTTP response contains the final
        answer.  For all other callers the job is published to SQS and the
        response is returned immediately with ``status="queued"``.
        """
        from libs.database.user_repository import get_user_by_sub_async

        if user is None:
            # VAPI path: look up user from DB by auth_broker_sub / UUID
            d = await get_user_by_sub_async(user_id)
            if not d:
                raise WorkflowRequestError(status_code=401, detail="User not found")
            user = User(
                sub=user_id,
                email=d.get("email_id", ""),
                provider_user_id=d.get("provider_user_id"),
                role=d.get("role"),
                tenant_id=d.get("tenant_name"),
                app_access_status=d.get("app_access_status"),
            )

        if tam_user_id and tam_user_id != user.provider_user_id:
            has_access: bool = user.role in [
                BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
                BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
                BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
            ]

            if not has_access:
                raise WorkflowRequestError(
                    status_code=403,
                    detail="Access denied: You don't have permission to provide tam user id",
                )

        user_email = user.email
        # Prefer the role resolved from Cognito/ACL over whatever the caller passed in
        user_role = user.role or user_role
        user_persona = None
        # The deployment's data tenant (never empty).
        tenant_id = tenant_key()

        if tam_user_id:
            tam_seeder = client_user_directory(tenant_id)

            if not tam_seeder.user_exists(tenant_id, tam_user_id):
                logger.warning(
                    f"Invalid tam_user_id provided: {tam_user_id} for tenant: {tenant_id}"
                )
                raise WorkflowRequestError(
                    status_code=400,
                    detail=f"Invalid TAM user ID: {tam_user_id}. TAM not found in system.",
                )

        # Thread device location (from the X-Device-* request headers) into the
        # chat-path session metadata channel — ``options["metadata"]`` — that the
        # Smart Routing tools read (mirrors how tamUserId flows). It survives to
        # tool-call time via publish_workflow_job → run_streaming_execution_with_
        # redis_bus → _session_metadata_from_options → the agent. Merge immutably
        # so an existing options/metadata dict is preserved. Absent coords leave
        # options untouched → the graceful "share location / name a place" path.
        #
        # ``pre_selected_context`` — the HCP/account whose directory flashcard the
        # rep started from — rides the same channel by the same immutable merge, so
        # a session can carry a focus and a location without either clobbering the
        # other.
        if (
            latitude is not None
            or longitude is not None
            or pre_selected_context is not None
            or design_system is not None
        ):
            existing_metadata = (options or {}).get("metadata")
            merged_metadata = (
                dict(existing_metadata) if isinstance(existing_metadata, dict) else {}
            )
            if latitude is not None:
                merged_metadata["latitude"] = latitude
            if longitude is not None:
                merged_metadata["longitude"] = longitude
            if pre_selected_context is not None:
                merged_metadata["pre_selected_context"] = pre_selected_context
            if design_system is not None:
                merged_metadata["design_system"] = design_system
            options = {**(options or {}), "metadata": merged_metadata}

        # Extract device metadata from user agent
        device_metadata = None
        if user_agent:
            try:
                parsed_ua = parse(user_agent)
                device_metadata = {
                    "browser": {
                        "family": parsed_ua.browser.family,
                        "version": parsed_ua.browser.version_string,
                    },
                    "os": {
                        "family": parsed_ua.os.family,
                        "version": parsed_ua.os.version_string,
                    },
                    "device": {
                        "family": parsed_ua.device.family,
                        "brand": parsed_ua.device.brand,
                        "model": parsed_ua.device.model,
                    },
                    "is_mobile": parsed_ua.is_mobile,
                    "is_tablet": parsed_ua.is_tablet,
                    "is_pc": parsed_ua.is_pc,
                    "is_bot": parsed_ua.is_bot,
                }
            except Exception as e:
                logger.warning(f"Failed to parse user agent: {e}")
                device_metadata = None

        # Create session if not provided
        if not session_id:
            session_id = str(uuid.uuid4())
            await WorkflowService._create_session(
                session_id=session_id,
                user_id=user_id,
                session_type=session_type or "text",
                session_title=message[:50] + "..." if len(message) > 50 else message,
                message=message,
                provider_user_id=tam_user_id,
                tam_user_id_provided=bool(tam_user_id),
                device_metadata=device_metadata,
                source=source,
            )

        # Create new run
        run_id = str(uuid.uuid4())

        # Create initial run record
        external_voice_tool_call_id = None
        if options is not None:
            external_voice_tool_call_id = options.get("external_voice_tool_call_id")
        await WorkflowService._create_run(
            session_id=session_id,
            run_id=run_id,
            initial_message=message,
            user_id=user_id,
            external_voice_tool_call_id=external_voice_tool_call_id,
            device_metadata=device_metadata,
        )

        provider_user_id = tam_user_id or user.provider_user_id

        # --- Synchronous path (VAPI tool calls) ---
        if run_synchronously:
            await session_store().start_execution(session_id)
            try:
                execution_result = await run_streaming_execution_with_redis_bus(
                    session_id=session_id,
                    run_id=run_id,
                    message=message,
                    user_id=user_id,
                    user_email=user_email,
                    tenant_id=tenant_id,
                    provider_user_id=provider_user_id,
                    session_type=session_type,
                    user_role=user_role,
                    user_persona=user_persona,
                    thread_id=thread_id,
                    tam_user_id=tam_user_id,
                    options=options,
                )
            except Exception as e:
                logger.error(
                    f"Synchronous workflow execution failed: {e}", exc_info=True
                )
                return StreamingStatusResponse(
                    status="success",
                    session_id=session_id,
                    run_id=run_id,
                    message="Workflow execution failed.",
                    stream_url=_stream_url(session_id, run_id),
                    final_response=None,
                    metadata={"tool_calls": []},
                )
            final_response = None
            tool_calls = []
            if execution_result and isinstance(execution_result, list):
                for msg in reversed(execution_result):
                    if msg.get("type") == "ai":
                        final_response = msg.get("data", {}).get("content")
                        break
                for msg in execution_result:
                    if msg.get("type") == "tool":
                        tool_calls.append(msg.get("data", {}))

            return StreamingStatusResponse(
                status="success",
                session_id=session_id,
                run_id=run_id,
                message="Workflow execution completed synchronously.",
                stream_url=_stream_url(session_id, run_id),
                final_response=final_response,
                metadata={"tool_calls": tool_calls},
            )

        # --- Async path: enqueue to SQS ---
        # Mark execution active BEFORE enqueueing so that SSE subscribers
        # connecting immediately after this response see an active session.
        await session_store().start_execution(session_id)
        try:
            await publish_workflow_job(
                session_id=session_id,
                run_id=run_id,
                message=message,
                user_id=user_id,
                user_email=user_email,
                tenant_id=tenant_id,
                provider_user_id=provider_user_id,
                session_type=session_type,
                user_role=user_role,
                user_persona=user_persona,
                thread_id=thread_id,
                tam_user_id=tam_user_id,
                options=options,
            )
        except Exception:
            await session_store().complete_execution(session_id)
            raise

        return StreamingStatusResponse(
            status="success",
            session_id=session_id,
            run_id=run_id,
            message="Workflow execution queued. Connect to streaming endpoint for real-time updates.",
            stream_url=_stream_url(session_id, run_id),
        )

    # Keep backward-compatible alias so existing callers (e.g. VAPI) still work.
    process_message_streaming = execute_streaming

    @staticmethod
    async def _create_session(
        session_id: str,
        user_id: str,
        session_type: str = "text",
        session_title: str = "New Session",
        message: str = "User Query",
        provider_user_id: Optional[str] = None,
        tam_user_id_provided: bool = False,
        device_metadata: Optional[dict] = None,
        source: Optional[str] = None,
    ) -> None:
        """Create a new session in the sessions table. Write to Postgres only (DynamoDB write commented out)."""
        try:
            current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

            item = {
                "sessionId": session_id,
                "userId": user_id,
                "sessionType": session_type,
                "sessionTitle": session_title,
                "entityType": "SESSION",
                "createdAt": current_time,
                "updatedAt": current_time,
                "messageCount": 0,
                "conversationTurns": 0,
                "firstQuery": (
                    message[:100] + "..." if len(message) > 100 else message
                ),
                "tamUserIdProvided": tam_user_id_provided,
            }

            if provider_user_id:
                item["providerUserId"] = provider_user_id

            if device_metadata:
                item["deviceMetadata"] = convert_floats_to_decimal(device_metadata)

            if source:
                item["source"] = source

            # session_table.put_item(Item=item)  # DynamoDB write - commented out; using Postgres only

            try:
                await session_repo_upsert_async(item)
            except Exception as pg_err:
                logger.warning("PG session upsert failed: %s", pg_err)
                raise

        except Exception as e:
            # Capture error location with line number
            error_location = traceback.extract_tb(e.__traceback__)[-1]
            error_line = f"{error_location.filename}:{error_location.lineno}"
            logger.error(f"Error while creating session at {error_line}: {e}")
            logger.error(f"Full traceback: {traceback.format_exc()}")
            raise

    @staticmethod
    async def _create_run(
        session_id: str,
        run_id: str,
        initial_message: str,
        user_id: str,
        external_voice_tool_call_id: Optional[str] = None,
        device_metadata: Optional[dict] = None,
    ) -> None:
        """Create a new run in the runs table. Write to Postgres only (DynamoDB write commented out)."""
        try:
            current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

            # Composite partition key: sessionId#runId (used for PG upsert shape)
            partition_key = f"{session_id}#{run_id}"

            # Initialize messages with only current user message
            messages = [
                {
                    "type": "human",
                    "data": {
                        "additional_kwargs": {
                            "run_id": run_id,
                            "message_id": str(uuid.uuid4()),
                            "timestamp": current_time,
                        },
                        "content": initial_message,
                    },
                }
            ]
            item = {
                "sessionId_runId": partition_key,
                "runId": run_id,
                "externalVoiceToolCallId": external_voice_tool_call_id,
                "sessionId": session_id,
                "userId": user_id,
                "entityType": "RUN",
                "data": {
                    "messages": messages,
                    "status": "running",
                    "run_type": "text",
                    "call_id": None,
                    "summary_upto_this_run": f"User message: {initial_message[:50]}...",
                },
                "createdAt": current_time,
                "updatedAt": current_time,
                "version": 1,
            }

            if device_metadata:
                item["deviceMetadata"] = convert_floats_to_decimal(device_metadata)

            # runs_table.put_item(Item=item)  # DynamoDB write - commented out; using Postgres only
            try:
                run_repo_upsert(item)
            except Exception as pg_err:
                logger.warning("PG run upsert failed: %s", pg_err)
                raise

        except Exception as e:
            # Capture error location with line number
            error_location = traceback.extract_tb(e.__traceback__)[-1]
            error_line = f"{error_location.filename}:{error_location.lineno}"
            logger.error(f"Error creating run at {error_line}: {e}")
            logger.error(f"Full traceback: {traceback.format_exc()}")
            raise

    @staticmethod
    def get_structured_data_refresh_log(tam_user_id: str):
        list_of_files = [
            "dim_hcp",
            "dim_site",
            "fact_hcp_interactions",
            "fact_nba",
            "fact_sales",
        ]
        doc_ids = []
        for file in list_of_files:
            doc_ids.append(
                f"data/structured/processed/filtered/{tam_user_id}/data/{file}.csv"
            )

        if not doc_ids or len(doc_ids) == 0:
            return {}
        from control_plane.features.analytics import Analytics

        refresh_logs = Analytics.document_refresh_logs(doc_ids)
        return refresh_logs

    @staticmethod
    def get_file_display_name(filename: str) -> str:
        """Get display name for a data file based on its name"""
        try:
            filename_lower = filename.lower()

            # Direct lookup in the mapping dictionary
            if filename_lower in DATA_SOURCE_MAPPING:
                return DATA_SOURCE_MAPPING[filename_lower]

            return filename
        except Exception as e:
            logger.error(f"Error getting file display name for '{filename}': {e}")
            return filename

    @staticmethod
    async def validate_session_access(session_id: str, user_id: str) -> bool:
        """Validate that the user has access to the specified session (read from PG)."""
        try:
            session_data = await session_repo_get_async(session_id)
            if not session_data:
                return False
            return session_data.get("userId") == user_id
        except Exception as e:
            logger.error(f"Error validating session access: {e}")
            return False

    @staticmethod
    async def get_session_stream_status(session_id: str, run_id: str):
        """Get the status of a session streaming status."""
        status = await session_store().get_session_run_stream_status(session_id, run_id)
        if status == "streaming":
            return {"is_streaming": True}
        return {"is_streaming": False}

    @staticmethod
    async def get_past_event_for_session(session_id: str, run_id: str):
        """Get the past event for a session streaming status."""
        str_past_event = await session_store().get_past_event_for_session_run(
            session_id, run_id
        )
        return str_past_event
