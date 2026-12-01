"""
Skill-based Polaris agent.

Uses a ReAct loop with on-demand skill loading. The agent discovers skills
via a catalog embedded in its system prompt, loads them as needed, and
follows the loaded skill's workflow to produce output.

This is a separate class from HarnessAgent to keep the skill-based architecture
clean while reusing the same infrastructure (streaming, S3, tools).
"""

import json
import os
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from libs.acls.acl_constants import BASE_APPLICATION_ROLES
from libs.commons.utils.convert_floats_to_decimal import (
    convert_decimals_to_float,
)
from libs.data_models.workflow.workflow_models import (
    DATA_SOURCE_MAPPING,
    PolarisAgentState,
)
from libs.logging.logging import get_logger
from libs.tenant_configs.gene.prompts._ai_dashboard.polaris_system_prompt import (
    POLARIS_SYSTEM_PROMPT,
)
from libs.tenant_configs.gene.workflow_tools.skill_tools import SKILL_TOOLS
from libs.tenant_configs.gene.workflow_tools.tools import (
    get_chart_schema,
    get_polaris_data_schema,
    plot_chart,
    python_executor,
)
from libs.tenant_configs.gene.workflow_tools.tools.profile_question_for_user import (
    profile_question_for_user,
)
from libs.utils.s3_sync import (
    POLARIS_LOCAL_PATH,
    ensure_polaris_data_available,
)
from libs.workflow.agent import _map_card_events, reasoning_summary_text
from libs.workflow.langfuse_client import apply_langfuse
from libs.workflow.llm_models import chat_model, get_llm_config, responses_kwargs
from libs.workflow.polaris_schema import (
    build_polaris_schema_digest,
    compute_manifest,
    manifest_hash,
)
from libs.workflow.reasoning_config import reasoning_for_source
from libs.workflow.skill_loader import get_loader
from libs.workflow.tools.get_document_data_refresh_log import (
    get_document_data_refresh_log,
)
from libs.workflow.tools.polaris_crm_tools import (
    get_crm_interaction,
    search_crm_interactions,
)
from libs.workflow.tools.polaris_entity_tools import (
    search_hcp_by_name,
    search_site_by_name,
)
from libs.workflow.tools.polaris_post_call_tools import (
    get_post_call_session,
    search_post_call_sessions,
)

logger = get_logger(__name__)

MAX_TURNS = 15
MAX_CRITIQUE_ITERATIONS = 2

TOOL_DISPLAY_NAMES = {
    "load_skill": "Loading skill",
    "list_skills": "Browsing skills",
    "read_skill_file": "Reading skill file",
    "plan_analysis": "Planning analysis",
    "python_executor": "Running analysis",
    "get_chart_schema": "Getting chart format",
    "get_polaris_data_schema": "Polaris Data Schema",
    "plot_chart": "Rendering chart",
    "ask_clarification": "Asking clarifying questions",
    "critique": "Reviewing analysis depth",
    "profile_question_for_user": "Data Profile",
    "search_post_call_sessions": "Searching post-call sessions",
    "get_post_call_session": "Loading post-call session",
    "search_crm_interactions": "Searching CRM interactions",
    "get_crm_interaction": "Loading CRM interaction",
    "search_hcp_by_name": "Resolving HCP name",
    "search_site_by_name": "Resolving site name",
}

# ENG-465: tools gated behind the existing Polaris-admin RBAC. Same role set as
# python_executor — extending coverage, not introducing a new mechanism.
_POLARIS_ADMIN_GATED_TOOLS = frozenset(
    {
        "python_executor",
        "profile_question_for_user",
        "search_post_call_sessions",
        "get_post_call_session",
        "search_crm_interactions",
        "get_crm_interaction",
        "search_hcp_by_name",
        "search_site_by_name",
    }
)

# Subset of gated tools that need tenant_name injected at invoke time so the
# repository layer can resolve the tenant UUID and scope queries.
#
# python_executor is included so query_db() can wrap every `sessions` /
# `hcp_interactions` SELECT with a TAM-end-user-scoped CTE before reaching
# Postgres — scoping is enforced at the SQL boundary, not via prompt-time
# discipline.
_TENANT_INJECTED_TOOLS = frozenset(
    {
        "search_post_call_sessions",
        "get_post_call_session",
        "search_crm_interactions",
        "get_crm_interaction",
        "search_hcp_by_name",
        "search_site_by_name",
        "python_executor",
    }
)


class PolarisAgent:
    def __init__(
        self,
        session_id: Optional[str] = None,
        session_type: Optional[str] = None,
        user_id: Optional[str] = None,
        provider_user_id: Optional[str] = None,
        user_role: Optional[str] = None,
        thread_id: Optional[str] = None,
        existing_messages: Optional[list] = None,
        run_id: Optional[str] = None,
        user_email: Optional[str] = None,
        tenant_id: Optional[str] = None,
        source: Optional[str] = None,
        user_persona: Optional[str] = None,
        client_system_prompt: Optional[str] = None,
        session_metadata: Optional[dict] = None,
    ):
        # Accepted for parity with HarnessAgent (shared _create_agent kwargs);
        # Polaris has no Smart Routing tools so session_metadata is unused here.
        self.client_system_prompt = client_system_prompt
        self.session_metadata = (
            session_metadata if isinstance(session_metadata, dict) else {}
        )
        # Set before the models are built — it selects the reasoning profile.
        self.source = source or "polaris_hq"
        reasoning = reasoning_for_source(self.source)
        self.model = chat_model(
            get_llm_config("polaris_agent"),
            lambda model, **params: ChatOpenAI(
                model=model,
                reasoning=reasoning,
                output_version="responses/v1",
                max_retries=3,
                **params,
            ),
        )
        # No ``summary`` key on purpose: the critique model runs inside the same
        # graph, so LangGraph's ``stream_mode="messages"`` would surface its
        # reasoning summaries to the user as if they were the main answer's.
        # Omitting the key means it emits no summary deltas at all.
        self.critique_model = chat_model(
            get_llm_config("polaris_critique"),
            lambda model, **params: ChatOpenAI(
                model=model,
                output_version="responses/v1",
                max_retries=2,
                **responses_kwargs(params),
            ),
        )

        self.session_id = session_id or str(uuid.uuid4())
        self.session_type = (session_type or "text").lower()
        self.user_id = user_id
        self.provider_user_id = provider_user_id
        self.user_role = user_role
        self.thread_id = thread_id or str(uuid.uuid4())
        self.existing_messages = existing_messages or []
        self.run_id = run_id
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.user_email = user_email
        self.tenant_id = tenant_id or os.getenv("TENANT_NAME")
        self.user_persona = user_persona

        # Polaris tools: skill tools + python_executor + chart tools + schema digest
        # ENG-465 adds tenant-scoped DB read tools (post-call, CRM, entity resolvers).
        self.tools = SKILL_TOOLS + [
            python_executor,
            get_chart_schema,
            get_polaris_data_schema,
            plot_chart,
            profile_question_for_user,
            search_post_call_sessions,
            get_post_call_session,
            search_crm_interactions,
            get_crm_interaction,
            search_hcp_by_name,
            search_site_by_name,
        ]
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.model = self.model.bind_tools(self.tools)

        # Streaming context (set during run_with_streaming)
        self._streaming_bus = None
        self._streaming_session_id = None

        # Active task plan state (set when plan_analysis tool fires)
        self._active_plan_id: Optional[str] = None
        self._active_plan_steps: list = []
        self._active_plan_cursor: int = 0

        # Tools that advance the plan cursor (analytical tools, not skill-loading)
        self._plan_tracked_tools = {"python_executor", "get_chart_schema", "plot_chart"}

        self._build_graph()

    def _build_system_prompt(self) -> str:
        """Build the system prompt with live skill catalog."""
        today_date = datetime.now(timezone.utc).strftime("%A, %B %d, %Y")
        loader = get_loader(self.tenant_id)
        catalog = loader.catalog_markdown()
        gene_tenant_uuid = loader.template_vars.get("gene_tenant_uuid", "")
        return POLARIS_SYSTEM_PROMPT.format(
            today_date=today_date,
            catalog=catalog,
            gene_tenant_uuid=gene_tenant_uuid,
        )

    def _build_graph(self):
        """Build the LangGraph workflow."""
        workflow = StateGraph(PolarisAgentState)

        workflow.add_node("inject_schema", self._inject_schema)
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", self._tool_node)
        workflow.add_node("critique", self._critique_node)

        workflow.set_entry_point("inject_schema")

        workflow.add_edge("inject_schema", "agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {"continue": "tools", "critique": "critique", "end": END},
        )
        workflow.add_edge("tools", "agent")
        workflow.add_conditional_edges(
            "critique",
            self._after_critique,
            {"iterate": "agent", "end": END},
        )

        checkpointer = InMemorySaver()
        self.graph = workflow.compile(checkpointer=checkpointer)

    async def _inject_schema(self, state: PolarisAgentState):
        """Inject a data-derived schema digest as a synthetic tool call/result pair.

        Runs only on first need for this thread or when the on-disk manifest
        (mtime + size + ETag) changes. The pair is structured so the existing
        tool-call streaming machinery surfaces it as a normal tool execution.
        """
        try:
            ensure_polaris_data_available()
        except Exception as e:
            logger.warning("[polaris-schema] sync failed before digest: %s", e)

        try:
            current_manifest = compute_manifest(POLARIS_LOCAL_PATH)
        except Exception as e:
            logger.warning("[polaris-schema] manifest compute failed: %s", e)
            return {"schema_manifest_hash": state.get("schema_manifest_hash")}

        current_hash = manifest_hash(current_manifest)

        prior_hash = None
        for msg in reversed(state["messages"]):
            if (
                isinstance(msg, ToolMessage)
                and getattr(msg, "name", None) == "get_polaris_data_schema"
            ):
                kwargs = getattr(msg, "additional_kwargs", {}) or {}
                prior_hash = kwargs.get("polaris_schema_manifest_hash")
                break

        if prior_hash and prior_hash == current_hash:
            logger.debug(
                "[polaris-schema] manifest unchanged (%s) — skipping injection",
                current_hash[:12],
            )
            return {"schema_manifest_hash": current_hash}

        try:
            digest = build_polaris_schema_digest(POLARIS_LOCAL_PATH)
        except Exception as e:
            logger.warning("[polaris-schema] digest build failed: %s", e)
            return {"schema_manifest_hash": prior_hash}

        tool_call_id = f"polaris_schema_{uuid.uuid4().hex[:12]}"
        schema_ai = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_polaris_data_schema",
                    "args": {},
                    "id": tool_call_id,
                    "type": "tool_call",
                }
            ],
            additional_kwargs={
                "run_id": self.run_id,
                "message_id": str(uuid.uuid4()),
            },
        )
        schema_tool = ToolMessage(
            content=digest.text,
            name="get_polaris_data_schema",
            tool_call_id=tool_call_id,
            additional_kwargs={
                "run_id": self.run_id,
                "message_id": str(uuid.uuid4()),
                "tool_display_name": "Polaris Data Schema",
                "polaris_schema_manifest_hash": digest.manifest_hash,
                "polaris_schema_stems": digest.stems,
            },
        )

        if self._streaming_bus and self._streaming_session_id:
            await self._streaming_bus.publish(
                self._streaming_session_id,
                {
                    "event_type": "tool_execution_start",
                    "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                    "run_id": self.run_id,
                    "tool_call_id": tool_call_id,
                    "tool_name": "get_polaris_data_schema",
                    "display_name": TOOL_DISPLAY_NAMES["get_polaris_data_schema"],
                    "tool_args": {},
                },
            )

        logger.info(
            "[polaris-schema] injected digest (manifest=%s, frames=%s)",
            digest.manifest_hash[:12],
            digest.stems,
        )
        return {
            "messages": [schema_ai, schema_tool],
            "schema_manifest_hash": digest.manifest_hash,
        }

    async def _should_continue(self, state: PolarisAgentState):
        messages = state["messages"]
        last_message = messages[-1]

        # MAX_TURNS guard
        if state.get("turn_count", 0) >= MAX_TURNS:
            logger.warning("MAX_TURNS (%d) reached, forcing end", MAX_TURNS)
            return "end"

        if last_message.tool_calls:
            return "continue"

        # If the agent asked for clarification or proposed a plan, end the run —
        # there is no analytical draft to evaluate, just a holding sentence.
        for msg in reversed(messages):
            # Stop scanning at the last real user message
            if isinstance(msg, HumanMessage) and not msg.additional_kwargs.get(
                "is_critique_feedback"
            ):
                break
            if isinstance(msg, ToolMessage) and getattr(msg, "name", None) in (
                "ask_clarification",
                "plan_analysis",
            ):
                logger.debug("%s detected — ending run", msg.name)
                return "end"

        # Critique is temporarily disabled — always ship the first draft.
        # The streaming layer reuses a single accumulation_key ("response_content")
        # across drafts, so an "iterate" verdict causes the UI to show both drafts
        # stitched together. Re-enable by returning "critique" here once the
        # streaming layer can cleanly supersede the prior draft.
        return "end"

    async def _after_critique(self, state: PolarisAgentState):
        """Route after critique: back to agent if iterating, else end."""
        if state.get("turn_count", 0) >= MAX_TURNS:
            return "end"
        if state.get("last_critique_verdict") == "iterate":
            return "iterate"
        return "end"

    def _sanitize_messages(self, messages: list) -> list:
        """Normalize message content so the OpenAI Responses API serializer doesn't choke.

        Historical AI messages may contain reasoning blocks (type='reasoning') that lack a
        'text' key. langchain_openai's _construct_responses_api_input assumes every content
        block has 'text', causing KeyError. Strip non-text blocks and collapse to a plain
        string so the payload is always valid.
        """
        safe = []
        for msg in messages:
            if not isinstance(msg, AIMessage):
                safe.append(msg)
                continue
            content = msg.content
            if isinstance(content, list):
                text_parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                plain = "\n".join(t for t in text_parts if t)
                if plain or msg.tool_calls:
                    msg = AIMessage(
                        content=plain,
                        tool_calls=msg.tool_calls,
                        additional_kwargs=msg.additional_kwargs,
                        id=msg.id,
                    )
                else:
                    # Empty AI message — skip to avoid confusing the API
                    continue
            safe.append(msg)
        return safe

    async def _call_model(self, state: PolarisAgentState, config: RunnableConfig):
        """Call the model with system prompt + skill catalog."""
        system_prompt = SystemMessage(self._build_system_prompt())
        safe_messages = self._sanitize_messages(list(state["messages"]))
        response = await self.model.ainvoke([system_prompt] + safe_messages, config)

        existing_run_id = response.additional_kwargs.get(
            "runId"
        ) or response.additional_kwargs.get("run_id")
        if not existing_run_id and self.run_id:
            response.additional_kwargs["run_id"] = self.run_id
        if "message_id" not in response.additional_kwargs:
            response.additional_kwargs["message_id"] = response.id

        # Track loaded skills from tool calls
        loaded_skills = list(state.get("loaded_skills", []))
        if response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "load_skill":
                    skill_name = tc["args"].get("skill_name", "")
                    if skill_name and skill_name not in loaded_skills:
                        loaded_skills.append(skill_name)

        turn_count = state.get("turn_count", 0) + 1

        return {
            "messages": [response],
            "loaded_skills": loaded_skills,
            "turn_count": turn_count,
        }

    async def _tool_node(self, state: PolarisAgentState):
        """Execute tool calls."""
        outputs = []
        for tool_call in state["messages"][-1].tool_calls:
            tool_args = tool_call["args"].copy()

            # ENG-465: same Polaris-admin gate, broadened to cover all DB-backed
            # analytics tools (python_executor + new post-call / CRM / resolver tools).
            if tool_call["name"] in _POLARIS_ADMIN_GATED_TOOLS:
                _polaris_admin_roles = {
                    BASE_APPLICATION_ROLES.SYSTEM_ADMIN_USER.value,
                    BASE_APPLICATION_ROLES.acme_ADMIN_USER.value,
                    BASE_APPLICATION_ROLES.TENANT_ADMIN_USER.value,
                }
                if self.user_role not in _polaris_admin_roles:
                    logger.warning(
                        "Blocked polaris_hq tool %s for non-admin user %s (role=%s)",
                        tool_call["name"],
                        self.user_id,
                        self.user_role,
                    )
                    outputs.append(
                        ToolMessage(
                            content=(
                                "Access denied: You do not have permission to "
                                "run Polaris analytics tools."
                            ),
                            name=tool_call["name"],
                            tool_call_id=tool_call["id"],
                            additional_kwargs={"run_id": self.run_id},
                        )
                    )
                    continue

            if tool_call["name"] == "python_executor":
                tool_args["source"] = self.source
                try:
                    ensure_polaris_data_available()
                    tool_args["workdir"] = str(POLARIS_LOCAL_PATH.resolve())
                except Exception as e:
                    logger.warning("[polaris] Failed to sync S3 data: %s", e)
                tool_args["user_email"] = self.user_email

            # profile_question_for_user runs the post-result EDA. It needs:
            #   - source/user_email so its internal python_executor probes
            #     land on the polaris_hq in-process path (same as the main
            #     agent's executor calls)
            #   - analysis_output + chart_payload: the verbatim outputs of
            #     the python_executor and plot_chart tools that JUST ran in
            #     this same turn. Pulled from the run's message history so
            #     the LLM never has to retype (and possibly truncate /
            #     hallucinate) the content. The sub-agent verifies the
            #     chart against these.
            if tool_call["name"] == "profile_question_for_user":
                tool_args["source"] = self.source
                tool_args["user_email"] = self.user_email

                latest_analysis = ""
                latest_chart = ""
                for prior in reversed(state["messages"]):
                    if not isinstance(prior, ToolMessage):
                        continue
                    name = getattr(prior, "name", None)
                    if not latest_analysis and name == "python_executor":
                        latest_analysis = (
                            prior.content
                            if isinstance(prior.content, str)
                            else str(prior.content)
                        )
                    elif not latest_chart and name == "plot_chart":
                        kwargs = getattr(prior, "additional_kwargs", {}) or {}
                        chart_data = kwargs.get("chart_data")
                        if chart_data is not None:
                            latest_chart = json.dumps(chart_data, default=str)
                        else:
                            latest_chart = (
                                prior.content
                                if isinstance(prior.content, str)
                                else str(prior.content)
                            )
                    if latest_analysis and latest_chart:
                        break
                tool_args["analysis_output"] = latest_analysis
                tool_args["chart_payload"] = latest_chart

            # ENG-465: inject tenant_name for DB-backed tools so the LLM never
            # sees the auth boundary in its tool schema. Repos resolve UUID.
            if tool_call["name"] in _TENANT_INJECTED_TOOLS:
                tool_args["tenant_name"] = self.tenant_id
                logger.debug(
                    "[polaris] injected tenant_name=%s for tool=%s",
                    self.tenant_id,
                    tool_call["name"],
                )

            if self._streaming_bus and self._streaming_session_id:
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "tool_execution_start",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "tool_call_id": tool_call["id"],
                        "tool_name": tool_call["name"],
                        "display_name": TOOL_DISPLAY_NAMES.get(
                            tool_call["name"], tool_call["name"]
                        ),
                        "tool_args": tool_call["args"],
                    },
                )

            # Emit task_plan event and store plan state for step tracking
            if (
                tool_call["name"] == "plan_analysis"
                and self._streaming_bus
                and self._streaming_session_id
            ):
                raw_steps = tool_call["args"].get("steps", [])
                enriched_steps = [
                    {
                        "step": s.get("step", "") if isinstance(s, dict) else s.step,
                        "tool": s.get("tool") if isinstance(s, dict) else s.tool,
                    }
                    for s in raw_steps
                ]
                # Store for step tracking
                self._active_plan_id = tool_call["id"]
                self._active_plan_steps = enriched_steps
                self._active_plan_cursor = 0
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "task_plan",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "tool_call_id": tool_call["id"],
                        "title": tool_call["args"].get("title", ""),
                        "steps": enriched_steps,
                    },
                )

            # Emit task_step_update(in_progress) when an analytical tool starts
            if (
                self._active_plan_id
                and tool_call["name"] in self._plan_tracked_tools
                and self._active_plan_cursor < len(self._active_plan_steps)
                and self._streaming_bus
                and self._streaming_session_id
            ):
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "task_step_update",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "plan_id": self._active_plan_id,
                        "step_index": self._active_plan_cursor,
                        "status": "in_progress",
                    },
                )

            # Emit clarification_request event before invoking the tool
            if (
                tool_call["name"] == "ask_clarification"
                and self._streaming_bus
                and self._streaming_session_id
            ):
                raw_questions = tool_call["args"].get("questions", [])
                enriched = [
                    {
                        "id": f"q_{i}",
                        "question": (
                            q.get("question", "") if isinstance(q, dict) else q.question
                        ),
                        "options": (
                            q.get("options", []) if isinstance(q, dict) else q.options
                        ),
                        "allow_multiple": (
                            q.get("allow_multiple", False)
                            if isinstance(q, dict)
                            else q.allow_multiple
                        ),
                        "default": (
                            q.get("default") if isinstance(q, dict) else q.default
                        ),
                    }
                    for i, q in enumerate(raw_questions)
                ]
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "clarification_request",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "tool_call_id": tool_call["id"],
                        "questions": enriched,
                    },
                )

            tool_result = await self.tools_by_name[tool_call["name"]].ainvoke(tool_args)
            logger.debug("Invoked tool %s", tool_call["name"])

            # ENG-470: surface tool failures on the SSE bus so the FE can swap
            # the spinner copy from "thinking..." to "retrying with corrected
            # code..." instead of the silent multi-minute hang that long
            # python_executor retries produced. The agent loop itself doesn't
            # change — the LLM still sees the [exit N] body in its history and
            # decides whether to retry — we just tell the wire about it.
            if (
                isinstance(tool_result, dict)
                and isinstance(tool_result.get("extra_kwargs"), dict)
                and tool_result["extra_kwargs"].get("success") is False
                and self._streaming_bus
                and self._streaming_session_id
            ):
                err_kwargs = tool_result["extra_kwargs"]
                prior_failures = self._count_prior_tool_failures(
                    state["messages"], tool_call["name"]
                )
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "tool_execution_error",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "tool_call_id": tool_call["id"],
                        "tool_name": tool_call["name"],
                        "display_name": TOOL_DISPLAY_NAMES.get(
                            tool_call["name"], tool_call["name"]
                        ),
                        "attempt_n": prior_failures + 1,
                        "error_type": err_kwargs.get("error_type"),
                        "error_message": err_kwargs.get("error_message"),
                        "exit_code": err_kwargs.get("exit_code"),
                    },
                )

            # Single live emit of the EDA Data Profile. Mirrors the task_plan /
            # clarification_request blocks above, but fires AFTER the tool runs
            # because the JSON payload comes from the tool result. The EDA
            # sub-agent's own python_executor calls are invoked directly inside
            # the wrapper and never touch this bus (contract §6.1).
            if (
                tool_call["name"] == "profile_question_for_user"
                and isinstance(tool_result, dict)
                and isinstance(tool_result.get("extra_kwargs"), dict)
                and tool_result["extra_kwargs"].get("data_profile")
                and self._streaming_bus
                and self._streaming_session_id
            ):
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "data_profile",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "tool_call_id": tool_call["id"],
                        "data_profile": tool_result["extra_kwargs"]["data_profile"],
                    },
                )

            # Emit task_step_update(complete) and advance cursor for tracked tools
            if (
                self._active_plan_id
                and tool_call["name"] in self._plan_tracked_tools
                and self._active_plan_cursor < len(self._active_plan_steps)
                and self._streaming_bus
                and self._streaming_session_id
            ):
                await self._streaming_bus.publish(
                    self._streaming_session_id,
                    {
                        "event_type": "task_step_update",
                        "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                        "run_id": self.run_id,
                        "plan_id": self._active_plan_id,
                        "step_index": self._active_plan_cursor,
                        "status": "complete",
                    },
                )
                self._active_plan_cursor += 1

                # Inject updated step constraint so agent knows what to do next
                remaining = len(self._active_plan_steps) - self._active_plan_cursor
                if remaining > 0:
                    constraint_text = self._build_step_constraint()
                    outputs.append(
                        HumanMessage(
                            content=constraint_text,
                            additional_kwargs={"is_step_constraint": True},
                        )
                    )
                else:
                    # All steps done — clear plan state
                    self._active_plan_id = None
                    self._active_plan_steps = []
                    self._active_plan_cursor = 0

            # Skill tools return plain strings; data tools return dicts with extra_kwargs
            if isinstance(tool_result, dict) and "extra_kwargs" in tool_result:
                additional_kwargs = tool_result["extra_kwargs"].copy()
                existing_run_id = additional_kwargs.get(
                    "runId"
                ) or additional_kwargs.get("run_id")
                if not existing_run_id and self.run_id:
                    additional_kwargs["run_id"] = self.run_id
                if "message_id" not in additional_kwargs:
                    additional_kwargs["message_id"] = str(uuid.uuid4())
                outputs.append(
                    ToolMessage(
                        content=tool_result["context"],
                        name=tool_call["name"],
                        tool_call_id=tool_call["id"],
                        additional_kwargs=additional_kwargs,
                    )
                )
            else:
                # Skill tools and simple tools return plain strings
                content = (
                    tool_result if isinstance(tool_result, str) else str(tool_result)
                )
                outputs.append(
                    ToolMessage(
                        content=content,
                        name=tool_call["name"],
                        tool_call_id=tool_call["id"],
                        additional_kwargs={
                            "run_id": self.run_id,
                            "message_id": str(uuid.uuid4()),
                        },
                    )
                )
        return {"messages": outputs}

    @staticmethod
    def _count_prior_tool_failures(messages, tool_name: str) -> int:
        """Number of failed invocations of `tool_name` since the last
        HumanMessage. Used to derive attempt_n on the tool_execution_error
        SSE event so the FE can render "retrying (attempt 3)..." if a tool
        keeps thrashing inside one turn."""
        count = 0
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                break
            if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == tool_name:
                kwargs = getattr(msg, "additional_kwargs", {}) or {}
                if kwargs.get("success") is False:
                    count += 1
        return count

    # --- Plan enforcement ---

    def _build_step_constraint(self, cursor: int = None) -> str:
        """Build the step-constraint message injected into the agent's context."""
        if not self._active_plan_steps:
            return ""
        if cursor is None:
            cursor = self._active_plan_cursor
        lines = [
            "[INTERNAL — Task Plan]\n"
            "You approved this analysis plan. Execute the remaining steps in order. "
            "Do NOT skip steps or change their order.\n"
        ]
        for i, step in enumerate(self._active_plan_steps):
            if i < cursor:
                prefix = "☑"
            elif i == cursor:
                prefix = "▶ ← DO THIS NEXT"
            else:
                prefix = "☐"
            label = step.get("label", step.get("step", ""))
            tool = step.get("tool", "")
            tool_hint = f" ({tool})" if tool else ""
            lines.append(f"  {prefix} Step {i + 1}: {label}{tool_hint}")
        if cursor < len(self._active_plan_steps):
            next_step = self._active_plan_steps[cursor]
            next_tool = next_step.get("tool", "")
            lines.append(f"\nCall `{next_tool}` now to execute Step {cursor + 1}.")
        return "\n".join(lines)

    # --- Critique node ---

    def _extract_text_from_content(self, content) -> str:
        """Extract plain text from a message content list (responses/v1 format)."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    texts.append(item.get("text", ""))
            return "\n".join(texts)
        return str(content)

    def _build_tool_call_summary(self, messages: list) -> str:
        """Build a compact summary of tool calls made so far, for the critique context."""
        lines = []
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    name = tc.get("name", "?")
                    args = tc.get("args", {})
                    arg_repr = json.dumps(args)[:200]
                    lines.append(f"- {name}({arg_repr})")
        return "\n".join(lines) if lines else "(no tool calls made)"

    async def _critique_node(self, state: PolarisAgentState):
        """Evaluate the draft response and either ship or send back for iteration."""
        from libs.tenant_configs.gene.prompts._ai_dashboard.polaris_system_prompt import (
            POLARIS_CRITIQUE_PROMPT,
        )

        iteration = state.get("critique_iterations", 0) + 1
        last_message = state["messages"][-1]
        draft_content = self._extract_text_from_content(last_message.content)
        tool_trace = self._build_tool_call_summary(state["messages"])

        # Extract the original user question (last non-critique HumanMessage = current turn)
        original_question = ""
        for msg in reversed(state["messages"]):
            if type(msg).__name__ == "HumanMessage" and not msg.additional_kwargs.get(
                "is_critique_feedback"
            ):
                original_question = self._extract_text_from_content(msg.content)
                break

        critique_system = POLARIS_CRITIQUE_PROMPT.format(
            iteration_n=iteration,
            max_iterations=MAX_CRITIQUE_ITERATIONS,
        )
        critique_user = (
            f"USER'S QUESTION:\n{original_question}\n\n"
            f"---\n\n"
            f"DRAFT RESPONSE:\n\n{draft_content}\n\n"
            f"---\n\n"
            f"TOOL CALLS MADE BY THE ANALYST:\n{tool_trace}"
        )

        if self._streaming_bus and self._streaming_session_id:
            await self._streaming_bus.publish(
                self._streaming_session_id,
                {
                    "event_type": "tool_execution_start",
                    "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
                    "run_id": self.run_id,
                    "tool_call_id": f"critique-{iteration}",
                    "tool_name": "critique",
                    "display_name": TOOL_DISPLAY_NAMES["critique"],
                    "tool_args": {},
                },
            )

        verdict = "ship"
        feedback = ""
        scores = {}
        rationale = ""
        try:
            response = await self.critique_model.ainvoke(
                [
                    SystemMessage(content=critique_system),
                    HumanMessage(content=critique_user),
                ]
            )
            raw = (
                response.content
                if isinstance(response.content, str)
                else self._extract_text_from_content(response.content)
            )
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
                if cleaned.endswith("```"):
                    cleaned = (
                        cleaned.rsplit("\n", 1)[0] if "\n" in cleaned else cleaned[:-3]
                    )
            parsed = json.loads(cleaned.strip())
            verdict = parsed.get("verdict", "ship")
            feedback = parsed.get("feedback", "")
            scores = parsed.get("scores", {})
            rationale = parsed.get("rationale", "")
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            logger.warning("Critique parsing failed: %s. Defaulting to ship.", e)
            rationale = "Critique output unparseable; shipping draft."

        logger.info(
            "Critique iteration %d: verdict=%s rationale=%r scores=%s",
            iteration,
            verdict,
            rationale,
            scores,
        )

        new_messages = []
        if verdict == "iterate" and iteration < MAX_CRITIQUE_ITERATIONS:
            feedback_msg = HumanMessage(
                content=(
                    f"[INTERNAL CRITIQUE — iteration {iteration} of {MAX_CRITIQUE_ITERATIONS}]\n\n"
                    f"Your previous draft was reviewed. Verdict: needs deeper analysis.\n\n"
                    f"Specific feedback:\n{feedback}\n\n"
                    f"Please run additional tool calls to address this feedback, then produce "
                    f"a refined response. Do not produce final text until you have run at least "
                    f"one more analysis informed by this feedback."
                ),
                additional_kwargs={
                    "run_id": self.run_id,
                    "message_id": str(uuid.uuid4()),
                    "is_critique_feedback": True,
                },
            )
            new_messages.append(feedback_msg)
        else:
            if verdict == "iterate":
                logger.info("Critique cap reached (iter=%d); forcing ship.", iteration)
            verdict = "ship"

        return {
            "messages": new_messages,
            "critique_iterations": iteration,
            "last_critique_verdict": verdict,
        }

    # --- Streaming (reuses HarnessAgent patterns) ---

    def _classify_chunk(self, message_chunk):
        """Determine event type and accumulation strategy."""
        message_type = type(message_chunk).__name__

        if message_type == "ToolMessage":
            return "tool_result", None, True

        if message_type == "HumanMessage":
            return "human_message", None, True

        if "AIMessage" in message_type:
            content = message_chunk.content

            if hasattr(message_chunk, "tool_calls") and message_chunk.tool_calls:
                tool_call = message_chunk.tool_calls[0]
                if (
                    tool_call.get("name")
                    and tool_call.get("args")
                    and tool_call.get("id")
                ):
                    return "tool_call", None, True
                return None, None, False

            if isinstance(content, list) and len(content) > 0:
                first_item = content[0]
                if isinstance(first_item, dict):
                    content_type = first_item.get("type")
                    if content_type == "reasoning":
                        reasoning_id = first_item.get("id")
                        summary = first_item.get("summary", [])
                        if summary and len(summary) > 0:
                            if not reasoning_id:
                                reasoning_id = getattr(
                                    self, "_current_reasoning_id", None
                                )
                            else:
                                self._current_reasoning_id = reasoning_id
                            return "reasoning_delta", reasoning_id, False
                        if reasoning_id:
                            self._current_reasoning_id = reasoning_id
                        return "reasoning_start", reasoning_id, False
                    elif content_type == "function_call":
                        if first_item.get("name") and first_item.get("arguments"):
                            return "tool_call", None, True
                        return None, None, False
                    elif content_type == "text":
                        return "content_delta", "response_content", False

            elif isinstance(content, str) and content:
                return "content_delta", "response_content", False
            elif content == "" or (isinstance(content, list) and len(content) == 0):
                return "message_start", None, False

        return "message_delta", None, False

    def _format_stream_event(self, message_chunk):
        """Format a message chunk into a structured streaming event."""
        event_type, accumulation_key, is_complete = self._classify_chunk(message_chunk)

        if event_type is None:
            return None

        message_dict = messages_to_dict([message_chunk])[0]

        event = {
            "event_type": event_type,
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
            "message": message_dict,
            "is_complete": is_complete,
            "run_id": self.run_id,
        }

        if "data" in message_dict and "additional_kwargs" in message_dict["data"]:
            message_dict["data"]["additional_kwargs"].update(
                {"message_id": message_dict["data"]["id"], "run_id": self.run_id}
            )

        if accumulation_key:
            event["accumulation_key"] = accumulation_key

        # Enrich tool_call with top-level fields
        if event_type == "tool_call":
            if hasattr(message_chunk, "tool_calls") and message_chunk.tool_calls:
                tc = message_chunk.tool_calls[0]
                event["tool_call_id"] = tc["id"]
                event["tool_name"] = tc["name"]
                event["display_name"] = TOOL_DISPLAY_NAMES.get(tc["name"], tc["name"])
                event["tool_args"] = tc["args"]

        # Enrich tool_result with top-level fields
        if event_type == "tool_result":
            event["tool_call_id"] = getattr(message_chunk, "tool_call_id", None)
            event["tool_name"] = getattr(message_chunk, "name", None)
            event["display_name"] = TOOL_DISPLAY_NAMES.get(
                getattr(message_chunk, "name", ""), ""
            )

        # Enrich reasoning_delta with top-level reasoning text
        if event_type == "reasoning_delta":
            event["reasoning_id"] = accumulation_key
            # Previously took ``summary[-1]`` and ``str()``-ed it, which for the
            # dict-shaped summary parts langchain-openai emits produced the
            # literal "{'index': 0, 'type': 'summary_text', 'text': '...'}"
            # rather than the text. Nothing consumes this field today (the FE
            # reads ``message.data.content[0].summary`` itself), so the bug was
            # invisible — but it would have been inherited by anything that did.
            event["reasoning_text"] = reasoning_summary_text(event)

        return event

    def _get_structured_data_refresh_log(self, tam_user_id: str):
        """Get structured data refresh log for a TAM user."""
        list_of_files = [
            "dim_hcp.csv",
            "dim_site.csv",
            "fact_hcp_interactions.csv",
            "fact_nba.csv",
            "fact_sales.csv",
        ]
        doc_ids = [f"filtered/{tam_user_id}/data/{f}" for f in list_of_files]
        if not doc_ids:
            return {}
        return get_document_data_refresh_log(doc_ids)

    def _build_structured_data(self, provider_user_id: str) -> list:
        """Build structured data from refresh logs."""
        if not provider_user_id:
            return []
        try:
            refresh_logs = self._get_structured_data_refresh_log(provider_user_id)
            if not refresh_logs or not isinstance(refresh_logs, dict):
                return []

            structured_data = []
            for doc_id, log_data in refresh_logs.items():
                if log_data is None:
                    continue
                filename = Path(doc_id).name
                if filename.endswith(".csv"):
                    filename = filename[:-4]
                display_name = DATA_SOURCE_MAPPING.get(filename, filename)
                structured_data.append(
                    {
                        "doc_id": doc_id,
                        "display_name": display_name,
                        "refresh_log": {
                            "lastCheckTimestamp": log_data.get("lastCheckTimestamp"),
                            "refreshTimestamp": log_data.get("refreshTimestamp"),
                        },
                    }
                )
            return structured_data
        except Exception as e:
            logger.warning("Failed to build structured data: %s", e)
            return []

    async def run_with_streaming(
        self, message: HumanMessage, streaming_bus, session_id: str
    ):
        """Run the workflow with streaming support."""
        from libs.data_models.streaming.streaming_models import TextEvent

        existing_run_id = message.additional_kwargs.get(
            "runId"
        ) or message.additional_kwargs.get("run_id")
        if not existing_run_id and self.run_id:
            message.additional_kwargs["run_id"] = self.run_id
        if "message_id" not in message.additional_kwargs:
            message.additional_kwargs["message_id"] = message.id

        json_safe_messages = convert_decimals_to_float(self.existing_messages)
        existing_langchain_messages = messages_from_dict(json_safe_messages)
        all_messages = existing_langchain_messages + [message]

        # If the user is resuming after a plan_analysis approval, inject step constraints
        if self._active_plan_steps and self._active_plan_cursor < len(
            self._active_plan_steps
        ):
            constraint_text = self._build_step_constraint()
            if constraint_text:
                all_messages.append(
                    HumanMessage(
                        content=constraint_text,
                        additional_kwargs={"is_step_constraint": True},
                    )
                )

        self._streaming_bus = streaming_bus
        self._streaming_session_id = session_id

        stream_config = apply_langfuse(
            self.config,
            session_id=session_id,
            user_id=self.user_id,
            run_id=self.run_id,
            trace_name="polaris-agent",
            tags=["polaris", self.source or "polaris_hq"],
            tenant_id=getattr(self, "tenant_id", None),
        )

        try:
            async for message_chunk, metadata in self.graph.astream(
                {
                    "messages": all_messages,
                    "loaded_skills": [],
                    "turn_count": 0,
                    "critique_iterations": 0,
                    "last_critique_verdict": None,
                    "schema_manifest_hash": None,
                },
                stream_config,
                stream_mode="messages",
            ):
                # Never stream critique node output, critique feedback, or internal step constraints
                if metadata.get("langgraph_node") == "critique":
                    continue
                # Skip LLM calls made INSIDE profile_question_for_user (the EDA
                # sub-agent loop and the explainer). They're tagged via
                # EDA_SUBAGENT_STREAM_TAG so Langfuse still sees them, but
                # their tokens must not leak into the main agent's
                # `response_content` accumulator on the FE — otherwise the
                # explainer's "I checked the chart's underlying numbers..."
                # prose gets concatenated with the main analytical narrative
                # in real time (vanishes on reload because the inner tokens
                # are never persisted to the graph state).
                tags = metadata.get("tags") or []
                if "polaris_eda_subagent" in tags:
                    continue
                chunk_kwargs = getattr(message_chunk, "additional_kwargs", {})
                if chunk_kwargs.get("is_critique_feedback") or chunk_kwargs.get(
                    "is_step_constraint"
                ):
                    continue
                event = self._format_stream_event(message_chunk)
                if event is None:
                    continue
                await streaming_bus.publish(session_id, event)

            # Get final state
            snap = self.graph.get_state(self.config)
            state_values = snap.values
            messages_dict = messages_to_dict(state_values["messages"])

            # Structured data refresh logs
            if self.provider_user_id and messages_dict:
                structured_data = self._build_structured_data(self.provider_user_id)
                if structured_data:
                    await streaming_bus.publish(
                        session_id,
                        {
                            "event_type": "post_run_info",
                            "timestamp": int(
                                datetime.now(timezone.utc).timestamp() * 1000
                            ),
                            "session_id": session_id,
                            "thread_id": self.run_id,
                            "message": {
                                "type": "StructuredDataLogs",
                                "data": structured_data,
                            },
                            "run_id": self.run_id,
                        },
                    )
                    for msg in reversed(messages_dict):
                        if msg.get("type") == "ai":
                            if "data" in msg and "additional_kwargs" in msg["data"]:
                                msg["data"]["additional_kwargs"]["structured_data"] = (
                                    structured_data
                                )
                            break

            # Emit chart_data events — ONLY for tool messages produced in THIS run.
            # state_values["messages"] is the FULL conversation history; scanning all
            # of it re-emits charts from prior turns (re-stamped with the current
            # run_id), which the frontend cannot dedupe by run_id and therefore renders
            # as a duplicate chart on follow-up turns that produced no chart of their own.
            # all_messages is the prefix passed into the graph this run, so anything
            # after it was generated by this run.
            new_messages_dict = messages_dict[len(all_messages) :]
            for msg in new_messages_dict:
                if msg.get("type") == "tool":
                    chart_data = (
                        msg.get("data", {})
                        .get("additional_kwargs", {})
                        .get("chart_data")
                    )
                    if chart_data:
                        await streaming_bus.publish(
                            session_id,
                            {
                                "event_type": "chart_data",
                                "timestamp": int(
                                    datetime.now(timezone.utc).timestamp() * 1000
                                ),
                                "session_id": session_id,
                                "run_id": self.run_id,
                                "chart_data": chart_data,
                            },
                        )

            # map_card parity with HarnessAgent. Polaris (gene) has no map tool
            # wired, so this is a no-op today; kept symmetric so a future map tool
            # on this agent streams cards identically. Same this-run-only scoping.
            for event in _map_card_events(new_messages_dict, session_id, self.run_id):
                await streaming_bus.publish(session_id, event)

            return messages_dict

        except Exception as e:
            tb_str = traceback.format_exc()
            error_location = traceback.extract_tb(e.__traceback__)[-1]
            error_line = f"{error_location.filename}:{error_location.lineno}"
            logger.error(
                "Error during Polaris agent execution at %s: %s", error_line, e
            )
            logger.error("Full traceback: %s", tb_str)

            error_event = TextEvent(
                session_id=session_id,
                message_id=str(uuid.uuid4()),
                timestamp=int(datetime.now().timestamp() * 1000),
            )
            await streaming_bus.handle_session_run_streaming_status(
                session_id, "failed", existing_run_id
            )
            await streaming_bus.publish(session_id, error_event.model_dump())
            raise
