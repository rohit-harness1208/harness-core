"""Start a voice call for the web app: build the assistant config, create the
call with the voice provider, record the session.

Copied from ``vapi/services/vapi_proxy_service.py``. Changes:

- Refusals are ``VoiceRequestError`` (same status and detail; the route answers
  with the same ``HTTPException``).
- The provider is the voice connector ``registry.voice(name)`` (faithful copies
  of the old providers); its errors keep their status and detail, its result is
  the old provider dict, and an unknown provider is the old 400.
- Sessions and runs go through ``Conversations``; the CRM through
  ``CallLogging``; ``User`` and roles are the auth copies; the assist and
  post-call configs are this feature's copies; Settings instead of env reads.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from libs.commons.utils.convert_floats_to_decimal import convert_floats_to_decimal
from libs.logging.logging import get_logger
from user_agents import parse

from control_plane.auth import Role as BASE_APPLICATION_ROLES
from control_plane.auth import User
from control_plane.connectors import registry
from control_plane.connectors.registry import UnknownConnector
from control_plane.connectors.voice import VoiceCall, VoiceConnectorError
from control_plane.features.call_logging import (
    CallLogEntry,
    UnknownProvider,
    resolve_crm,
)
from control_plane.features.voice.domain.errors import VoiceRequestError
from control_plane.features.voice.services.assist_config import (
    get_assist_agent_config,
)
from control_plane.features.voice.services.post_call_config import (
    get_post_call_agent_config,
)
from control_plane.tenancy import client_user_directory, session_flags, tenant_key

logger = get_logger(__name__)

# The old factory's providers, in its order (for the unknown-provider detail).
SUPPORTED_PROVIDERS = ("vapi", "voice-vendor")


def _conversations():
    from control_plane.features.conversations import Conversations

    return Conversations()


def run_repo_list_by_session_id(session_id: str) -> list:
    return _conversations().list_runs(session_id)


async def upsert_from_item_async(item: dict) -> bool:
    return await _conversations().upsert_session(item)


def _provider_dict(call: VoiceCall, provider_name: str) -> Dict[str, Any]:
    """The old providers' normalized response, from the connector's ``VoiceCall``."""
    if provider_name == "voice-vendor":
        return {
            "call_id": call.call_id,
            "connection_url": None,  # voice-vendor uses token-based connection
            "token": call.token,
            "status": "created",
            "raw_response": call.raw,
            "room_name": call.room_name,
            "participant_name": call.participant_name,
            "expires_at": call.expires_at,
            "eval_run_id": call.eval_run_id,
        }
    return {
        "call_id": call.call_id,
        "connection_url": call.connection_url,
        "token": None,  # VAPI doesn't use tokens for web calls
        "status": call.status,
        "raw_response": call.raw,
    }


class VapiProxyService:
    @staticmethod
    async def _get_latest_text_run_summary(session_id: str, current_run_id: str) -> str:
        """Get the latest text run summary (read from PG), excluding the current run."""
        if not session_id:
            return ""

        try:
            runs = run_repo_list_by_session_id(session_id)

            # Filter out the current run and get only text runs with summaries
            text_runs_with_summary = []
            for run in runs:
                run_id = run.get("runId")
                data = run.get("data", {})
                summary = data.get("summary_upto_this_run", "")

                # Skip current run and only include text runs with summaries
                if run_id != current_run_id and summary and summary.strip():
                    created_at = run.get("createdAt", 0)
                    text_runs_with_summary.append(
                        {
                            "runId": run_id,
                            "summary": summary.strip(),
                            "createdAt": created_at,
                        }
                    )

            if not text_runs_with_summary:
                logger.debug(
                    f"No text runs with summary found for session {session_id}"
                )
                return ""

            # Sort by createdAt to get the latest one
            text_runs_with_summary.sort(key=lambda x: x["createdAt"], reverse=True)
            latest_run = text_runs_with_summary[0]

            logger.debug(
                f"Found latest text run summary from run {latest_run['runId']}"
            )
            return latest_run["summary"]

        except Exception as e:
            logger.error(f"Error getting latest text run summary: {str(e)}")
            return ""

    @staticmethod
    def _validate_tam_user_id_access(user: User, tam_user_id: Optional[str]) -> None:
        """Validate if user has access to provide tam_user_id."""
        if not tam_user_id:
            return

        if user.provider_user_id == tam_user_id:
            return

        has_access: bool = user.role in [
            BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
            BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
            BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
        ]

        if not has_access:
            raise VoiceRequestError(
                status_code=403,
                detail="Access denied: You don't have permission to provide tam user id",
            )

    @staticmethod
    def _validate_client_system_prompt_access(
        user, client_system_prompt: Optional[str]
    ) -> None:
        """Validate that only system admin users can pass a client_system_prompt."""
        if not client_system_prompt:
            return

        if user.role != BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value:
            raise VoiceRequestError(
                status_code=403,
                detail="Access denied: Only system admin users can provide a client_system_prompt",
            )

    @staticmethod
    def _validate_tam_exists(tam_user_id: Optional[str], tenant: str) -> None:
        """Validate that the TAM user ID exists in the system."""
        if not tam_user_id:
            return

        tam_seeder = client_user_directory(tenant)

        if not tam_seeder.user_exists(tenant, tam_user_id):
            logger.warning(
                f"Invalid tam_user_id provided: {tam_user_id} for tenant: {tenant}"
            )
            raise VoiceRequestError(
                status_code=400,
                detail=f"Invalid TAM user ID: {tam_user_id}. TAM not found in system.",
            )

        # Get TAM details for logging
        tam_data = tam_seeder.get_user_data(tenant, tam_user_id)
        if tam_data:
            logger.debug(
                f"TAM verified: {tam_data.get('first_name')} {tam_data.get('last_name')} ({tam_user_id})"
            )
        else:
            logger.debug(
                f"TAM verified: {tam_user_id} (no additional details available)"
            )

    @staticmethod
    def _validate_assistant_config(assistant: Dict[str, Any]) -> None:
        """Validate assistant configuration."""
        if not assistant:
            raise VoiceRequestError(
                status_code=400,
                detail="Assistant configuration is required",
            )
        if not assistant.get("tam_user_id"):
            raise VoiceRequestError(
                status_code=400,
                detail="Assistant configuration is required",
            )

    @staticmethod
    def _validate_session_type(session_type: str) -> None:
        """Validate session type."""
        if not session_type:
            raise VoiceRequestError(
                status_code=400,
                detail="Session type is required",
            )

        if session_type not in ["voice", "post_call"]:
            raise VoiceRequestError(
                status_code=400,
                detail="Invalid session type - must be 'voice' or 'post_call'",
            )

    @staticmethod
    async def _get_crm_call_context(
        tenant_id: str,
        call_id: str,
        session_id: str | None = None,
        provider_user_id: str | None = None,
    ) -> Optional[Dict[str, Any]]:
        """Who/where/when for the CRM call a post-call session was started for
        (calendar's "Start Call" button) — used to prime the system prompt.
        Best-effort: unsupported provider or a read failure both return None
        rather than blocking call start.

        Also records the session↔call link up front (best-effort, never raises)
        — otherwise nothing durable remembers which CRM call this session was
        started for. The post-call extraction pipeline can only find what the
        conversation itself said, so without this a Save/Submit later creates a
        NEW Call2 record instead of updating the one the rep actually started
        from (see lookup_existing_call.py)."""
        try:
            services = resolve_crm("crm", tenant_id)
        except UnknownProvider:
            return None
        if session_id:
            try:
                await services.call_log.link_started_call(
                    CallLogEntry(
                        tenant=tenant_id,
                        provider=services.call_log_provider,
                        session_id=session_id,
                        external_call_id=call_id,
                        provider_user_id=provider_user_id,
                    )
                )
            except Exception as e:
                logger.warning(
                    f"[vapi_proxy] linking session {session_id} to call {call_id} failed: {e}"
                )
        try:
            return await services.get_call_prompt_context.execute(tenant_id, call_id)
        except Exception as e:
            logger.warning(
                f"[vapi_proxy] crm call context lookup failed tenant={tenant_id} call_id={call_id}: {e}"
            )
            return None

    @staticmethod
    async def _get_assistant_config(
        session_type: str,
        session_id: str,
        user_id: str,
        tam_user_id: str,
        run_id: str,
        tenant_id: str,
        is_existing_session: bool = False,
        user_email: Optional[str] = None,
        persona: Optional[str] = None,
        client_system_prompt: Optional[str] = None,
        user_role: Optional[str] = None,
        selected_sub_ta: Optional[str] = None,
        crm_call_context: Optional[Dict[str, Any]] = None,
        pre_selected_context: Optional[Dict[str, Any]] = None,
        execution_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate assistant configuration based on session type."""
        if session_type == "voice":
            # Get latest text run summary from dynamo db
            # Skip the current run_id since that won't have summary yet
            summary_until_last_run = None
            if is_existing_session:
                summary_until_last_run = (
                    await VapiProxyService._get_latest_text_run_summary(
                        session_id, run_id
                    )
                )
                logger.debug(
                    f"Retrieved summary for voice session: {len(summary_until_last_run)} chars"
                )

            # Keyword args for persona / client_system_prompt: these were two
            # positional calls into a signature whose 8th parameter is ``persona``,
            # so the no-persona branch passed ``client_system_prompt`` AS the
            # persona — the admin prompt override was silently discarded and its
            # text used for persona-scoped tool selection instead. Both are
            # optional and independent, so one call with keywords is also the
            # honest shape.
            return get_assist_agent_config(
                session_id,
                user_id,
                tam_user_id,
                run_id,
                summary_until_last_run,
                tenant_id,
                user_email,
                persona=persona,
                client_system_prompt=None if persona else client_system_prompt,
                pre_selected_context=pre_selected_context,
                execution_type=execution_type,
            )
        elif session_type == "post_call":
            # Same keyword-arg fix as the "voice" branch above: the 7th
            # parameter of get_post_call_agent_config is ``persona``, so the
            # no-persona branch passed ``client_system_prompt`` AS the persona —
            # the admin prompt override was discarded and its text echoed into
            # call metadata as the persona for post-call extraction.
            return await get_post_call_agent_config(
                session_id,
                user_id,
                tam_user_id,
                run_id,
                tenant_id,
                user_email,
                persona=persona,
                client_system_prompt=None if persona else client_system_prompt,
                user_role=user_role,
                selected_sub_ta=selected_sub_ta,
                crm_call_context=crm_call_context,
                pre_selected_context=pre_selected_context,
                execution_type=execution_type,
            )
        else:
            logger.warning(
                f"Invalid session type: {session_type}. Defaulting to voice."
            )
            # Same keyword-arg fix as the "voice" branch above: passed
            # positionally, client_system_prompt landed in `persona`.
            return get_assist_agent_config(
                session_id,
                user_id,
                tam_user_id,
                run_id,
                None,
                tenant_id,
                user_email,
                persona=persona,
                client_system_prompt=None if persona else client_system_prompt,
                pre_selected_context=pre_selected_context,
                execution_type=execution_type,
            )

    @staticmethod
    async def _create_session_record(
        session_id: str,
        user_id: str,
        session_type: str,
        provider_user_id: str,
        tam_user_id_provided: bool = False,
        device_metadata: Optional[dict] = None,
    ) -> None:
        """Create session record. Write to Postgres only (DynamoDB write commented out)."""
        current_time = int(datetime.now(timezone.utc).timestamp() * 1000)

        logger.debug(f"Creating {session_type.upper()} session {session_id}")

        item = {
            "sessionId": session_id,
            "userId": user_id,
            "providerUserId": provider_user_id,
            "tamUserIdProvided": tam_user_id_provided,
            "sessionType": session_type,
            "originalSessionType": session_type,
            "callId": None,
            "messageCount": 0,
            "conversationTurns": 0,
            "firstQuery": f"{session_type.title()} session",
            "updatedAt": current_time,
            "createdAt": current_time,
            "entityType": "SESSION",
        }

        if device_metadata:
            item["deviceMetadata"] = convert_floats_to_decimal(device_metadata)

        # session_table.put_item(Item=item)

        try:
            await upsert_from_item_async(item)
        except Exception as pg_err:
            logger.warning("PG session upsert failed: %s", pg_err)

    @staticmethod
    async def _create_voice_call(
        assistant_config: Dict[str, Any],
        session_id: str,
        run_id: str,
        provider_name: str = "vapi",
    ) -> Dict[str, Any]:
        """Create voice call using the specified provider via VoiceProviderFactory."""
        logger.debug(f"Creating voice call with provider: {provider_name}")
        name = provider_name.lower().strip()
        try:
            connector = registry.voice(name)
        except UnknownConnector:
            logger.error(f"Invalid voice provider: {name}")
            raise VoiceRequestError(
                status_code=400,
                detail=f"Invalid voice provider: {name}. "
                f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}",
            )
        logger.debug(f"Creating voice provider: {name}")
        try:
            call = await connector().create_call(
                assistant_config=assistant_config,
                session_id=session_id,
                run_id=run_id,
            )
        except VoiceConnectorError as error:
            raise VoiceRequestError(error.status_code, error.detail)
        return _provider_dict(call, name)

    @staticmethod
    async def create_web_call(
        body_json: Dict[str, Any], user: User, user_agent: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create a secure VAPI web call with proper validation and access control.

        Args:
            body_json: Request body containing assistant configuration
            user: Authenticated user
            user_agent: User agent string from request headers

        Returns:
            Minimal response with connection details only
        """
        try:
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
            # Extract and validate assistant configuration
            assistant = body_json.get("assistant", {})
            VapiProxyService._validate_assistant_config(assistant)

            # Determine which voice provider to use (default: vapi for backward compat)
            provider_name = assistant.get("provider", "vapi")

            # Generate new session ID if not provided in the body
            existing_session_id = assistant.get("session_id")
            session_id = existing_session_id or str(uuid.uuid4())
            # Generate new run ID everytime
            run_id = str(uuid.uuid4())

            session_type = assistant.get("session_type", "")
            # Set by vox's product connector to mark a sim/eval run (vs a real
            # call) — see is_hipaa_compliance_enabled. Anything else, or
            # absent (the normal case), is treated as a real call.
            execution_type = assistant.get("execution_type")
            tam_user_id = assistant.get(
                "tam_user_id"
            )  ##tam user id will always be there since we are validating payload above

            client_system_prompt = assistant.get("client_system_prompt")
            selected_sub_ta = assistant.get("selected_sub_ta")

            # Validate that only system admins can pass client_system_prompt
            VapiProxyService._validate_client_system_prompt_access(
                user, client_system_prompt
            )

            # Validate access control for tam_user_id
            VapiProxyService._validate_tam_user_id_access(user, tam_user_id)

            # The deployment's data tenant (never empty).
            tenant_id = tenant_key()

            # Validate that TAM exists in the system
            VapiProxyService._validate_tam_exists(tam_user_id, tenant_id)

            # Validate session type
            VapiProxyService._validate_session_type(session_type)

            # Use authenticated user ID from JWT/session
            user_id = user.sub or user.id

            logger.debug(
                f"VAPI proxy request - session_type: {session_type}, user_id: {user_id}, tenant_id: {tenant_id}",
                extra={"session_id": session_id, "user_id": user_id},
            )

            # The CRM call this post-call session is for (started via the calendar's
            # "Start Call" button) — primes the system prompt with who/where/when.
            # Best-effort: never blocks call start on a CRM read failure.
            crm_call_context = None
            # The rep's HCP/HCO pick, read for BOTH session types:
            #   * post_call — TASelectionModal's pick for an unplanned call;
            #   * voice (pre-call) — the HCP/account whose directory flashcard the
            #     rep tapped "Pre call" from. Without it the pre-call agent opened
            #     with "what would you like to prep for?" and then asked which HCP
            #     they meant, having just been shown that HCP's card.
            # Passed through as-is; a pick with no provider_user_id is a freeform
            # name not in the directory.
            incoming_metadata = assistant.get("metadata") or {}
            pre_selected_context = incoming_metadata.get("pre_selected_context") or None
            if session_type == "post_call":
                crm_context = incoming_metadata.get("crm_context") or {}
                call_id = crm_context.get("callId")
                if call_id:
                    crm_call_context = await VapiProxyService._get_crm_call_context(
                        tenant_id, call_id, session_id, tam_user_id
                    )
                # Backend is authoritative, not whatever build the rep's app
                # happens to be running: a stale/cached frontend could still
                # send this payload after the flag is turned off for their
                # tenant/rollout list. Null it out rather than act on it —
                # falls back to the pre-existing ask/confirm flow exactly as
                # if the rep had never pre-selected anything.
                #
                # Deliberately post_call-only. hcp_hco_preselection_<tenant> gates
                # the ROLLOUT of TASelectionModal's post-call HCP/HCO fields; the
                # pre-call flashcard footer is already shipped and gated by its own
                # precallAvailable / is_precall_text_available flags. Gating a bug
                # fix on an unrelated rollout flag would ship it dark. Locked by
                # tests/unit/vapi/test_precall_focus_voice.py.
                if (
                    pre_selected_context
                    and not await session_flags.is_hcp_hco_preselection_enabled(
                        tenant_id, tam_user_id
                    )
                ):
                    pre_selected_context = None

            # Generate full assistant config SERVER-SIDE ONLY
            assistant_config = await VapiProxyService._get_assistant_config(
                session_type,
                session_id,
                user_id,
                tam_user_id,
                run_id,
                tenant_id,
                bool(existing_session_id),
                user.email,
                None,
                client_system_prompt,
                user_role=user.role,
                selected_sub_ta=selected_sub_ta,
                crm_call_context=crm_call_context,
                pre_selected_context=pre_selected_context,
                execution_type=execution_type,
            )

            # Create session record in Postgres if not existing session
            if not bool(existing_session_id):
                await VapiProxyService._create_session_record(
                    session_id,
                    user_id,
                    session_type,
                    tam_user_id,
                    bool(tam_user_id),
                    device_metadata,
                )

            # Voice-Wars sim (Option B): if the trigger carries a simulate block,
            # forward it to vox so create_room spawns the in-process sim caller.
            # vox double-gates this on VOX_SIM_USER_ENABLED (dev-on, qa/prod-off),
            # so it's inert outside dev even if a block is sent. Calls with no
            # block are byte-identical to today.
            if provider_name == "voice-vendor":
                sim_block = assistant.get("sim_user") or assistant.get("simulate")
                if sim_block is not None:
                    assistant_config["sim_user"] = sim_block

            # Create voice call via provider abstraction
            provider_response = await VapiProxyService._create_voice_call(
                assistant_config, session_id, run_id, provider_name
            )

            logger.debug(f"Voice call created successfully via {provider_name}")
            logger.debug(f"Provider response keys: {list(provider_response.keys())}")

            configured_metadata = assistant_config.get("metadata")
            summary_until_last_run = None
            if configured_metadata:
                summary_until_last_run = configured_metadata.get("summaryUntilLastRun")

            # Build provider-aware minimal response for the frontend
            if provider_name == "voice-vendor":
                minimal_response = {
                    "id": provider_response.get("call_id", "call_id_not_provided"),
                    "roomToken": provider_response.get(
                        "token"
                    ),  # Token used as connection credential
                    "sessionId": session_id,
                    "runId": run_id,
                    "provider": provider_name,
                    "webCallUrl": provider_response.get("room_name", ""),
                    "status": provider_response.get("status", "created"),
                    "summary_until_last_run": summary_until_last_run,
                    # Present only when this call carried a sim_user block — vox
                    # mints it in the same /api/rooms/create round trip
                    # (spawn_sim_run) and returns it as eval_run_id; null for a
                    # normal (non-simulation) call. Lets whoever triggered a
                    # harness-initiated sim query the verdict via vox's
                    # GET /api/eval/runs/{run_id} without a separate handshake.
                    "evalRunId": provider_response.get("eval_run_id"),
                }
            else:
                # VAPI (default / backward-compatible)
                minimal_response = {
                    "id": provider_response.get("call_id"),
                    "sessionId": session_id,
                    "runId": run_id,
                    "provider": provider_name,
                    "webCallUrl": provider_response.get("connection_url"),
                    "status": provider_response.get("status"),
                    "summary_until_last_run": summary_until_last_run,
                }

            logger.debug(
                f"Returning response to frontend: id={minimal_response.get('id')}, provider={provider_name}"
            )
            return minimal_response

        except VoiceRequestError:
            raise
        except Exception as e:
            logger.error(f"Error in VAPI proxy service: {str(e)}")
            raise VoiceRequestError(
                status_code=500, detail=f"Error creating voice session: {str(e)}"
            )
