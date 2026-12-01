"""``ask_agent`` — a voice agent hands one question to the full chat agent.

The voice model answers simple things itself and delegates the rest
(analysis, comparisons, many records, anything it has no direct tool for):
this tool runs one chat-agent turn (``AgentOrchestration.answer``) with the
call's rep, whose own tools and skills do the work, and returns the reply
cleaned up for speech. Voice only: it is never bound in a chat session (a chat
agent asking itself would loop).

On a speech-to-speech pipeline where the voice model calls no tools (it only
delegates), ``ask`` (``AgentOrchestration.ask``) is the same turn without the
tool call: GPT-Live's client delegation (``connectors/voice/gpt_live.py``)
answers each delegation with it.
"""

# Copied from ``workflow/services/get_analysis.py`` (``GetAnalysisService``).
# Changes: a core builtin tool (``AskAgent``, enabled per client with
# ``builtin_tools``) over the VAPI tool path (``VoiceToolRunner``) instead of its
# own route; the turn runs through ``AgentOrchestration.answer`` in a session of
# its own (nothing is persisted to the call's session) instead of conversations'
# ``Chat``; the rep, account, persona and session are declared voice needs; a
# turn that outlives ``TIMEOUT_SECONDS`` answers with ``TIMEOUT_TEXT`` (the
# VAPI tool timeout is 300s); the request parsing and the 403 branch are gone
# (the voice tool path parses the call); ``_strip_markdown``,
# ``_prepare_vapi_result``, the answer-style suffix and the 5000-char cap are
# unchanged.

from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any, Optional

from langchain_core.messages import HumanMessage
from libs.logging.logging import get_logger

from control_plane.agent.tools.base import BaseTool, Need
from control_plane.agent.tools.spec import ParamSpec, ToolSpec, VoiceBinding

logger = get_logger(__name__)

# VAPI docs: tool result must be a single-line string; large or multiline
# results are silently dropped (content: null) or cause parsing errors.
# Evidence: ~2k chars succeeded, ~20k chars failed. 5000 is a safe ceiling.
MAX_VAPI_RESULT_CHARS = 5000
# Under the voice tool's 300s server timeout, so the caller hears a reply.
TIMEOUT_SECONDS = 290.0
TIMEOUT_TEXT = "I could not get that answer in time. Please ask again in chat."

# Appended to the question the chat agent answers. The result is truncated
# from the END, so asking for the conclusion first means the cap can only ever
# cost supporting detail.
VOICE_ANSWER_STYLE = (
    "\n\n[Answering for a VOICE call: lead with the direct answer in one or "
    "two sentences, then supporting detail. Plain prose, no tables or "
    "markdown, and do not use render_table: state the items in prose. If "
    "there is no data, say so plainly in the first sentence.]"
)

VOICE_DESCRIPTION = """Hand the user's question to the full assistant and get back a short answer to speak.
- Use it for anything that needs the user's data or an analysis and that no other tool answers directly: comparisons, rankings, trends, many records.
- Call it as soon as it is needed, with the user's question in full. Do not ask permission or describe what you are about to do.
- It is slower than other tools; wait for the result. If it returns nothing usable, say you do not have that and stop."""

SPEC = ToolSpec(
    name="ask_agent",
    voice_description=VOICE_DESCRIPTION,
    params=(
        ParamSpec(
            "query",
            {
                "type": "string",
                "description": "The user's question in full, with any names, "
                "products, time frame and metric they mentioned.",
            },
        ),
    ),
    voice_required=("query",),
    voice=VoiceBinding(
        "ask-agent",
        "One moment, let me check.",
        "Still working on it, thanks for waiting.",
    ),
)


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting that doesn't translate well to voice."""
    # Remove markdown tables: | col1 | col2 | and |---|---|
    text = re.sub(r"\|[-:]+\|[-:|\s]*", " ", text)  # header separators
    text = re.sub(r"\|", ", ", text)  # pipe chars to commas
    # Remove bold/italic markers
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # **bold**
    text = re.sub(r"\*([^*]+)\*", r"\1", text)  # *italic*
    text = re.sub(r"__([^_]+)__", r"\1", text)  # __bold__
    text = re.sub(r"_([^_]+)_", r"\1", text)  # _italic_
    # Remove markdown links: [text](url) -> text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove markdown headers: ## Header -> Header
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Clean up multiple spaces/commas
    text = re.sub(r",\s*,", ",", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def spoken_answer(final_response: Any, max_chars: Optional[int] = None) -> str:
    """Sanitize the agent's reply so VAPI can reliably consume it.

    ``max_chars`` replaces the VAPI cap (e.g. GPT-Live's 500-token appends)."""
    limit = MAX_VAPI_RESULT_CHARS if max_chars is None else max_chars
    if not final_response:
        return "Execution Completed"

    if isinstance(final_response, list):
        text_parts = []
        for block in final_response:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif isinstance(block, str):
                text_parts.append(block)
        result = " ".join(text_parts) if text_parts else "Execution Completed"
    else:
        result = str(final_response)

    # Strip markdown formatting before truncation (tables inflate char count)
    result = _strip_markdown(result)

    if len(result) > limit:
        logger.warning(
            f"Truncating ask_agent response from {len(result)} "
            f"to {limit} chars for voice"
        )
        result = (
            result[:limit] + " [Truncated for voice. Full results available in chat.]"
        )

    # VAPI requires single-line strings; newlines cause parsing errors
    return result.replace("\n", " ").replace("\r", "")


class AskAgent(BaseTool):
    """The builtin ``ask_agent``: one chat-agent turn for a voice call."""

    name = "ask_agent"
    spec = SPEC
    #: never bound in a chat session (see ``agent.tools.registry``)
    on_chat = False
    voice_needs = {
        "provider_user_id": Need.SELECTED_REP,
        "user_id": Need.USER,
        "persona": Need.PERSONA,
        "session_id": Need.SESSION,
    }

    def __init__(self, orchestration: Optional[Any] = None) -> None:
        self._orchestration = orchestration

    @property
    def orchestration(self) -> Any:
        if self._orchestration is None:
            # imported here: the orchestration imports the tool registry
            from control_plane.agent.orchestration import AgentOrchestration

            self._orchestration = AgentOrchestration()
        return self._orchestration

    async def run(self, args: dict[str, Any], config: Any = None) -> dict:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"context": "No question was given.", "extra_kwargs": None}
        answer = await ask(
            self.orchestration,
            query,
            user_id=args.get("user_id"),
            provider_user_id=args.get("provider_user_id"),
            persona=args.get("persona"),
            session_id=args.get("session_id"),
        )
        return {"context": answer, "extra_kwargs": None}


async def ask(
    orchestration: Any,
    query: str,
    *,
    user_id: Optional[str] = None,
    provider_user_id: Optional[str] = None,
    persona: Optional[str] = None,
    session_id: Optional[str] = None,
    timeout: Optional[float] = None,
    max_chars: Optional[int] = None,
    history: Optional[list] = None,
    on_event: Optional[Any] = None,
    thread_id: Optional[str] = None,
    session_metadata: Optional[dict] = None,
) -> str:
    """One chat-agent turn for a voice call's question, as a short spoken
    answer: ``ask_agent``'s tool body, shared with voice connectors that
    delegate without a tool call (GPT-Live's client delegation). ``timeout``
    (default ``TIMEOUT_SECONDS``) answers with ``TIMEOUT_TEXT``; ``max_chars``
    replaces the VAPI cap. ``history``: earlier messages of the conversation
    (stored dicts) the agent sees before the question; none by default."""
    start = time.monotonic()
    logger.info(f"[ask_agent] START session={session_id} query_len={len(query)}")
    request = _request(
        query,
        {
            "user_id": user_id,
            "provider_user_id": provider_user_id,
            "persona": persona,
        },
        session_id,
        history,
        thread_id,
        session_metadata,
    )
    try:
        reply = await asyncio.wait_for(
            (
                orchestration.answer(request, on_event)
                if on_event is not None
                else orchestration.answer(request)
            ),
            TIMEOUT_SECONDS if timeout is None else timeout,
        )
    except asyncio.TimeoutError:
        logger.warning(f"[ask_agent] TIMEOUT session={session_id}")
        return TIMEOUT_TEXT
    answer = spoken_answer(reply, max_chars)
    logger.info(
        f"[ask_agent] DONE in {time.monotonic() - start:.1f}s "
        f"session={session_id} result_len={len(answer)}"
    )
    return answer


def _request(
    query: str,
    args: dict[str, Any],
    call_session: Optional[str],
    history: Optional[list] = None,
    thread_id: Optional[str] = None,
    session_metadata: Optional[dict] = None,
) -> Any:
    from control_plane.agent.domain.requests import RunRequest

    # A session of its own: the turn's live events reach no subscriber of the
    # call's session, and nothing is stored on it.
    session = f"{call_session or 'voice'}-ask-agent-{uuid.uuid4().hex[:8]}"
    return RunRequest(
        message=HumanMessage(content=f"{query}{VOICE_ANSWER_STYLE}"),
        session_id=session,
        existing_messages=list(history) if history else None,
        # the call's conversation: its live cards and design system are the chat's
        thread_id=thread_id,
        session_metadata=session_metadata,
        session_type="voice",
        user_id=args.get("user_id"),
        provider_user_id=args.get("provider_user_id"),
        user_role="user",
        user_persona=args.get("persona"),
    )


__all__ = ["AskAgent", "SPEC", "TIMEOUT_TEXT", "ask", "spoken_answer"]
