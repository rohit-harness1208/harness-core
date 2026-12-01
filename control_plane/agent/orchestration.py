"""``AgentOrchestration``: run one agent turn with the deployment's plugins.

Copied from ``libs/workflow/agent.py`` (``HarnessAgent.__init__``'s set-up and
``run_with_streaming``). Changes: the turn's pieces come from the kernel
(runtime, session store) and the agent's modules (context, tools, prompt,
model); the runtime streams the events, this publishes them, then adds the
data-freshness rows and the cards as the agent did, and reports a failed run
the same way (a ``failed`` status and an error text event, then re-raise; a
model that could not be built re-raises its own error with no event). The
generic data-freshness rows read the refresh log through ``refresh_logs`` (the
dataset refresh log belongs to analytics; the caller hands its lookup in).
"""

from __future__ import annotations

import asyncio
import traceback
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import messages_from_dict
from libs.commons.utils.convert_floats_to_decimal import convert_decimals_to_float
from libs.logging.logging import get_logger

from control_plane.agent.context.builder import (
    RefreshLogs,
    SystemPrompt,
    build_context,
    build_structured_data,
)
from control_plane.agent.domain.errors import ModelBuildFailed
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.kernel import AgentKernel, current_kernel
from control_plane.agent.reasoning import reasoning_for_turn
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.streaming import card_events
from control_plane.agent.tools.registry import document_sources, session_tools
from control_plane.agent.tools.voice import VoiceToolRunner
from control_plane.connectors.llm import AGENT_USE_CASE, AgentModel, LlmGateway
from control_plane.tenancy import get_tenant_context

logger = get_logger(__name__)


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class AgentOrchestration:
    """Runs agent turns (chat) and voice tool calls for this deployment."""

    def __init__(
        self,
        kernel: Optional[AgentKernel] = None,
        *,
        refresh_logs: Optional[RefreshLogs] = None,
    ) -> None:
        self._kernel = kernel
        self.refresh_logs = refresh_logs

    @property
    def kernel(self) -> AgentKernel:
        return self._kernel or current_kernel()

    @property
    def session_store(self) -> Any:
        """The process's session store (SSE subscribe; drained on shutdown)."""
        return self.kernel.session_store

    @property
    def voice_plugins(self) -> tuple:
        """The voice-turn plugins this deployment's client turned on (its ``voice_plugins``)."""
        return self.kernel.voice_plugins

    @staticmethod
    def spoken(text: Any, max_chars: Optional[int] = None) -> str:
        """``text`` as a spoken reply: markdown stripped, one line, capped."""
        # imported here: the builtin tools import the orchestration
        from control_plane.agent.tools.builtin.ask_agent import spoken_answer

        return spoken_answer(text, max_chars)

    # ---------- voice (VAPI / voice-vendor) tool calls ----------

    def voice_tool_name(self, tenant: str, tool_id: str) -> Optional[str]:
        return VoiceToolRunner.tool_id_to_name(tenant, tool_id)

    async def invoke_voice_tool(self, tenant: str, tool_id: str, body: Any) -> dict:
        return await VoiceToolRunner().invoke(tenant, tool_id, body)

    # ---------- one turn, for its reply only ----------

    async def answer(self, request: RunRequest, on_event: Optional[Any] = None) -> Any:
        """Run one turn for a caller that wants only the reply: a voice agent
        delegating a question (core's ``ask_agent``, or a speech-to-speech
        pipeline's delegation backend). The last AI message's content (a text
        or content blocks; None when there is none)."""
        messages = await self.run(request, on_event)
        for message in reversed(messages):
            if message.get("type") == "ai":
                return (message.get("data") or {}).get("content")
        return None

    async def ask(self, query: str, **kwargs: Any) -> str:
        """``answer`` for a voice call's question, as a short spoken reply
        (core ``ask_agent``'s turn: its request, timeout and clean-up; keyword
        arguments as ``ask_agent.ask``). For voice connectors that delegate
        without a tool call (GPT-Live's client delegation)."""
        # imported here: the builtin tools import the orchestration
        from control_plane.agent.tools.builtin.ask_agent import ask

        return await ask(self, query, **kwargs)

    # ---------- one chat turn ----------

    def model_for(self, context: Any) -> AgentModel:
        """The turn's model, through the client's LLM gateway (``pre_call_agent``)."""
        return AgentModel(
            LlmGateway.for_client(get_tenant_context().config),
            AGENT_USE_CASE,
            reasoning=reasoning_for_turn(context.source, context.session_type),
        )

    async def run(self, request: RunRequest, on_event: Optional[Any] = None) -> list:
        """Run one turn, publishing its events; the conversation's messages
        (stored dicts) after it. ``on_event`` (async) also sees each event as it is
        published: a voice call narrates the run's progress with it."""
        kernel = self.kernel
        store = kernel.session_store
        context = build_context(request)
        model = self.model_for(context)
        tools = session_tools(
            context.tenant_id,
            context.persona,
            context.provider_user_id,
            context.session_type,
        )
        context.document_sources = document_sources(context.tenant_id, tools)
        prompt = SystemPrompt(context)
        session_id = context.session_id
        run_id = context.run_id

        timer = TurnTimer(context)
        context.timer = timer
        timer.start()

        message = request.message
        # Check if message already has run_id in additional_kwargs
        existing_run_id = message.additional_kwargs.get(
            "runId"
        ) or message.additional_kwargs.get("run_id")
        if not existing_run_id and run_id:
            message.additional_kwargs["run_id"] = run_id
        if "message_id" not in message.additional_kwargs:
            message.additional_kwargs["message_id"] = message.id

        # First convert Decimals to floats to avoid JSON serialization errors
        json_safe_messages = convert_decimals_to_float(context.existing_messages)
        # Prepare all messages (existing + current)
        all_messages = messages_from_dict(json_safe_messages) + [message]
        context.messages = all_messages

        try:
            messages_dict: list = []
            async for item in kernel.runtime.run(model, tools, prompt, context):
                if isinstance(item, RunFinished):
                    messages_dict = item.messages
                    continue
                timer.mark_event(item.get("event_type"))
                # Stream different types of content
                await store.publish(session_id, item)
                if on_event is not None:
                    try:
                        await on_event(item)
                    except Exception:  # a listener never fails the turn
                        logger.warning("on_event listener failed", exc_info=True)

            # Add structured_data to the last AI message before returning. It
            # does blocking I/O (S3/DB refresh-log lookups, tenant config reads);
            # run it off the event loop so this post-run tail doesn't freeze the
            # worker for other concurrent sessions.
            if context.provider_user_id and messages_dict:
                structured_data = await asyncio.to_thread(
                    build_structured_data,
                    context,
                    context.provider_user_id,
                    self.refresh_logs,
                )
                if structured_data:
                    await store.publish(
                        session_id,
                        {
                            "event_type": "post_run_info",
                            "timestamp": _now_ms(),
                            "session_id": session_id,
                            "thread_id": run_id,
                            "message": {
                                "type": "StructuredDataLogs",
                                "data": structured_data,
                            },
                            "run_id": run_id,
                        },
                    )
                    # Find the last AI message in this run and add structured_data
                    # to its additional_kwargs
                    for msg in reversed(messages_dict):
                        if msg.get("type") == "ai":
                            if "data" in msg and "additional_kwargs" in msg["data"]:
                                msg["data"]["additional_kwargs"]["structured_data"] = (
                                    structured_data
                                )
                            break

            # Cards from THIS run's tool messages only (all_messages is the
            # prefix passed in), so a prior turn's card is not re-emitted on
            # follow-up turns.
            new_messages_dict = messages_dict[len(all_messages) :]
            for event in card_events(new_messages_dict, session_id, run_id):
                await store.publish(session_id, event)

            timer.log_turn()
            return messages_dict

        except ModelBuildFailed as failed:
            # Before any event: the caller reports it, as when the old agent
            # failed to build its model in __init__.
            raise failed.original
        except Exception as e:
            from libs.data_models.streaming.streaming_models import TextEvent

            # Capture full traceback with line numbers
            tb_str = traceback.format_exc()
            error_location = traceback.extract_tb(e.__traceback__)[-1]
            error_line = f"{error_location.filename}:{error_location.lineno}"

            logger.error(f"Error during agent execution at {error_line}: {e}")
            logger.error(f"Full traceback: {tb_str}")
            timer.log_turn()

            # Stream error if something goes wrong
            error_event = TextEvent(
                session_id=session_id,
                message_id=str(uuid.uuid4()),
                timestamp=int(datetime.now().timestamp() * 1000),
            )
            await store.handle_session_run_streaming_status(
                session_id, "failed", existing_run_id
            )
            await store.publish(session_id, error_event.model_dump())
            raise


__all__ = ["AgentOrchestration"]
