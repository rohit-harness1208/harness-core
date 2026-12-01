"""The ``AgentRuntime`` socket: the loop that runs one turn.

A runtime gets the turn's model (``connectors.llm.AgentModel``), its tools
(``BaseTool``s), its system prompt (``context.builder.SystemPrompt``) and its
context (``AgentContext``), and yields the frontend's stream events as the
turn goes, then one ``RunFinished`` with the conversation's messages (stored
dicts). The orchestration publishes the events and does what follows a run
(data-freshness rows, cards). The kernel picks the deployment's runtime from
``clients/<x>/config.yaml`` (``agent_runtime``, default ``langgraph_agent``).

``TurnTimer`` is the turn's latency clock, shared by the runtime (model and
tool steps) and the orchestration (first token of each kind).
"""

from __future__ import annotations

import dataclasses
import time
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, ClassVar, Optional, Union

from libs.logging.logging import get_logger

from control_plane.config import get_settings

logger = get_logger(__name__)


@dataclasses.dataclass
class RunFinished:
    """The last item a runtime yields: the conversation after the turn (the
    input messages and this turn's, as stored dicts)."""

    messages: list


RuntimeItem = Union[dict, RunFinished]


class AgentRuntime(ABC):
    """Runs one turn of the agent loop."""

    name: ClassVar[str]

    @abstractmethod
    def run(
        self, model: Any, tools: list, prompt: Any, context: Any
    ) -> AsyncIterator[RuntimeItem]:
        """Stream events (dicts) for one turn, then ``RunFinished``.

        Raises ``ModelBuildFailed`` when the model cannot be built (before any
        event); any other error propagates for the orchestration to report.
        """


def _turn_timing_enabled() -> bool:
    """One structured [turn_timing] line per turn with the "time to first X"
    latency milestones. Opt-in via ``HARNESS_TURN_TIMING_ENABLED`` so it only
    emits where explicitly enabled and never floods other deployments' logs."""
    return get_settings().orchestration.turn_timing_enabled


class TurnTimer:
    """Per-turn latency milestones and per-step timing lines.

    Copied from ``libs/workflow/agent.py`` (``HarnessAgent._mark_turn``,
    ``_log_turn_timing`` and ``_log_timing``), unchanged apart from reading
    the turn's fields from its context.
    """

    def __init__(self, context: Any) -> None:
        self.context = context
        self.t0: Optional[float] = None
        self.marks: Optional[dict] = None

    def start(self) -> None:
        """Turn-level latency clock. All "time to first X" marks are measured
        from here (the moment the worker starts this turn) and summed up in one
        [turn_timing] line at the end."""
        self.t0 = time.perf_counter()
        self.marks = {}

    def mark(self, name: str) -> None:
        """Record a per-turn latency milestone (first-write-wins), relative to the
        turn start.

        Answers four "time to first X" questions that the per-step ``[timing]``
        logs alone cannot, because they are cross-node (the OpenAI call lives in
        the model step but the reasoning/content chunks surface in the stream):
          1. server receive -> first OpenAI call (``first_openai_call``)
          2. -> first reasoning token          (``first_reasoning``)
          3. -> first non-reasoning token      (``first_content``)
          (4. -> first visible token in the FE is client-side; measure it from
           the SSE stream with a local latency harness that reads the stream.)

        First-write-wins so tool round-trips (the model runs T+1 times per turn)
        don't overwrite the first mark. Gated by ``_turn_timing_enabled()`` so it
        is a true no-op (not even a ``perf_counter`` read) where disabled. Also a
        no-op if the turn was not started (e.g. a direct node call in a test).
        """
        if not _turn_timing_enabled():
            return
        marks = self.marks
        if marks is None or name in marks:
            return
        marks[name] = time.perf_counter() - self.t0

    def mark_event(self, event_type: Optional[str]) -> None:
        """Marks 2 & 3: first reasoning token vs first non-reasoning
        (visible-text) token. first_token is whichever arrives first. Only
        reasoning_delta carries an actual reasoning-summary token —
        reasoning_start fires when the block opens with an empty summary (no
        token yet), so marking on it would stamp the milestone early and
        first-write-wins would then lock the wrong time in."""
        if event_type == "reasoning_delta":
            self.mark("first_reasoning")
            self.mark("first_token")
        elif event_type == "content_delta":
            self.mark("first_content")
            self.mark("first_token")
        elif event_type == "tool_call":
            self.mark("first_tool_call")

    def log_turn(self) -> None:
        """Emit a single greppable ``[turn_timing]`` summary line for the turn.

        One line per turn (negligible cost), so latency milestones are visible in
        plain logs without Langfuse (disabled in dev/qa). Absent marks render as
        ``na`` — e.g. ``first_reasoning`` never fires on the Azure path, which
        streams content as a plain string with no reasoning summary chunks.
        """
        if not _turn_timing_enabled():
            return
        marks = self.marks
        if not marks:
            return
        marks.setdefault("total", time.perf_counter() - self.t0)

        def fmt(key: str) -> str:
            value = marks.get(key)
            return f"{value:.3f}s" if value is not None else "na"

        ctx = self.context
        logger.info(
            "[turn_timing] component=workflow_agent tenant_id=%s source=%s "
            "session_type=%s run_id=%s first_openai_call=%s first_token=%s "
            "first_reasoning=%s first_content=%s first_tool_call=%s total=%s",
            ctx.tenant_id,
            ctx.source,
            ctx.session_type,
            ctx.run_id,
            fmt("first_openai_call"),
            fmt("first_token"),
            fmt("first_reasoning"),
            fmt("first_content"),
            fmt("first_tool_call"),
            fmt("total"),
        )

    def step(
        self,
        step: str,
        start: float,
        *,
        tool_name: Optional[str] = None,
        size: Optional[int] = None,
    ) -> None:
        """One ``[timing]`` line for a step of the turn."""
        ctx = self.context
        tool_text = f" tool={tool_name}" if tool_name else ""
        size_text = f" size={size}" if size is not None else ""
        logger.info(
            "[timing] component=workflow_agent step=%s tenant_id=%s "
            "session_type=%s source=%s user_id=%s provider_user_id=%s persona=%s "
            "elapsed=%.3fs%s%s",
            step,
            ctx.tenant_id,
            ctx.session_type,
            ctx.source,
            ctx.user_id,
            ctx.provider_user_id,
            ctx.persona,
            time.perf_counter() - start,
            tool_text,
            size_text,
        )


__all__ = ["AgentRuntime", "RunFinished", "RuntimeItem", "TurnTimer"]
