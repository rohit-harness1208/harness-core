"""Status: what the person sees while the assistant works, written for what they asked.

A turn can take seconds. Silence feels broken, and a stock "Thinking…" says nothing. The status narrator
writes short lines about THIS request, in the person's own words ("Checking payer access for Yeztugo"),
and shows each at the moment its stage happens.

Speed is the point, so the work is done up front and in parallel, and the moments only reveal it:

- the moment the turn starts, one small fast model writes the first line from the request, and a second
  call, in parallel, writes the lines for the later stages (looking things up, making a change, preparing a
  view) in the same words;
- when the harness's own events say a stage has happened (a lookup came back, a change is being made, a view
  was asked for) the line for it is shown at once: no model call is on that path.

Nothing here knows a tool, a domain or a client, and the model is told to name what the person asked about,
never how it is done (no tools, queries, steps or models), so what reaches the screen is safe to show a
client. A line that cannot be written is simply not shown: the narrator never fails a turn, and a late line
never replaces a newer one.

A plugin of the core like the presenter: chosen by name in the client's ``config.yaml`` (``adaptive.status``,
``kernel.STATUS_NARRATORS``), off unless a client turns it on.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.learning.domain.digest import text_of

logger = get_logger(__name__)

#: the event the screens render
STATUS = "adaptive_status"

#: a line that takes longer than this to write is not worth showing any more
TIMEOUT_S = 4.0

RULES = """Write short status lines of 3 to 8 words, present tense, sentence case, no final punctuation. Name \
what the person asked about in their own words ("Checking payer access for Yeztugo", "Pulling your overdue \
tasks", "Ranking your top prescribers"), so each line could only belong to this request.
Never mention how the work is done: no tools, databases, queries, SQL, models, steps, systems or the assistant \
itself. Do not state results, figures or conclusions, and never promise that something is nearly done."""

FIRST_SYSTEM = (
    "You write the one-line status a person sees on their screen the moment they send a request to an "
    "assistant, while it starts working.\n\n" + RULES + "\nWrite ONE line."
)

PLAN_SYSTEM = (
    "You write the status lines a person sees on their screen while an assistant works on their request, for "
    "the stages that come after it has started.\n\n"
    + RULES
    + """
Write one line for each stage, all about this request and each moving it forward:
- gathering: the assistant is looking the information up;
- changing: the assistant is making a change to the person's own records (leave it empty unless the request \
asks for a change);
- building: the assistant is preparing a visual to show beside its answer."""
)

FIRST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["line"],
    "properties": {"line": {"type": "string"}},
}
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["gathering", "changing", "building"],
    "properties": {
        "gathering": {"type": "string"},
        "changing": {"type": "string"},
        "building": {"type": "string"},
    },
}

#: the stages the harness can announce, in the order a turn goes through them (an earlier stage is never
#: shown after a later one)
STAGES = ("understanding", "gathering", "changing", "building")
_RANK = {stage: n for n, stage in enumerate(STAGES)}


def _clean(line: Any) -> str:
    return " ".join(str(line or "").split()).rstrip(".…")


def conversation_so_far(messages: list, limit: int = 4) -> str:
    """The last few exchanges before this request, as lines, for the lines to build on."""
    lines: list[str] = []
    for message in messages[:-1][-limit:]:
        kind = getattr(message, "type", "")
        text = " ".join(text_of(getattr(message, "content", "")).split())
        if kind in ("human", "ai") and text:
            lines.append(f"{'User' if kind == 'human' else 'Assistant'}: {text}")
    return "\n".join(lines)


class StatusOut:
    """Where the narrator's events go. The narrator starts before the turn that will carry them exists, so
    events wait here until the turn connects its sink."""

    def __init__(self) -> None:
        self._sink: Optional[Callable[[dict[str, Any]], None]] = None
        self._held: list[dict[str, Any]] = []

    def emit(self, event: dict[str, Any]) -> None:
        if self._sink is not None:
            self._sink(event)
        else:
            self._held.append(event)

    def connect(self, sink: Callable[[dict[str, Any]], None]) -> None:
        self._sink = sink
        held, self._held = self._held, []
        for event in held:
            sink(event)


class StatusNarrator:
    """Writes the status lines of one turn and hands each to ``emit`` (the ``adaptive_status`` event)."""

    def __init__(
        self,
        model: Any,
        emit: Callable[[dict[str, Any]], None],
        *,
        timeout_s: float = TIMEOUT_S,
        min_gap_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model, self._emit = model, emit
        self._timeout, self._min_gap, self._clock = timeout_s, min_gap_s, clock
        self._tasks: set[asyncio.Task] = set()
        self._plan: Optional[asyncio.Task] = None
        self._seq = 0  # lines handed out so far
        self._last_at = -1e9
        self._last_text = ""
        self._answering = False
        self._rank = -1  # the furthest stage shown
        self._said: set[str] = set()

    # ------------------------------------------------------------------ what the turn tells it

    def begin(self, request: str, context: str = "") -> None:
        """The turn starts: write the first line and, in parallel, the lines for the stages to come."""
        request = request.strip()
        if not request:
            return
        user = f"The person asked: {request}\n" + (
            f"Earlier in this conversation:\n{context}\n" if context.strip() else ""
        )
        self._spawn(self._first(user))
        self._plan = self._spawn(self._planned(user))

    def gathered(self) -> None:
        """A lookup came back."""
        if not self._answering:
            self._spawn(self._reveal("gathering"))

    def changing(self) -> None:
        """A change to the person's records is being made."""
        self._spawn(self._reveal("changing"))

    def building(self) -> None:
        """A visual was asked for, to show beside the answer."""
        self._spawn(self._reveal("building"))

    def answering(self) -> None:
        """The answer has started to appear: lines about earlier stages are no longer worth showing."""
        self._answering = True

    def cancel(self) -> None:
        for task in list(self._tasks):
            task.cancel()

    # ------------------------------------------------------------------------------- the lines

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro, name="status")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _ask(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        async def once() -> dict[str, Any]:
            reply = await self._model.json(
                purpose="status",
                system=system,
                user=user,
                schema=schema,
                max_output_tokens=120,
            )
            return dict(reply.data)

        async def with_retry() -> dict[str, Any]:
            try:
                return await once()
            except (
                ValueError
            ):  # an empty or broken reply from the small model: once more, it is quick
                return await once()

        return await asyncio.wait_for(with_retry(), self._timeout)

    async def _first(self, user: str) -> None:
        try:
            line = _clean(
                (await self._ask(FIRST_SYSTEM, user, FIRST_SCHEMA)).get("line")
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:  # a status line never fails the turn
            logger.warning(
                "[status] no first line: %s: %s",
                type(error).__name__,
                error or "timed out",
            )
            return
        await self._show("understanding", line)

    async def _planned(self, user: str) -> dict[str, str]:
        try:
            plan = await self._ask(PLAN_SYSTEM, user, PLAN_SCHEMA)
            return {
                k: _clean(plan.get(k)) for k in ("gathering", "changing", "building")
            }
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning(
                "[status] no plan: %s: %s", type(error).__name__, error or "timed out"
            )
            return {}

    async def _reveal(self, stage: str) -> None:
        """Show the line written in advance for ``stage`` (waiting for it if the plan is still being written)."""
        if self._plan is None:
            return
        plan = await asyncio.shield(self._plan)
        if stage == "gathering" and self._answering:
            return
        await self._show(stage, plan.get(stage, ""))

    async def _show(self, stage: str, line: str) -> None:
        if not line or line == self._last_text or line in self._said:
            return
        if _RANK[stage] < self._rank:
            return  # a slow line about a stage that has already passed
        wait = self._min_gap - (self._clock() - self._last_at)
        if wait > 0:
            await asyncio.sleep(wait)  # no flicker: lines are spaced
            if (stage == "gathering" and self._answering) or _RANK[stage] < self._rank:
                return
        self._seq += 1
        self._rank = _RANK[stage]
        self._last_at, self._last_text = self._clock(), line
        self._said.add(line)
        self._emit(
            {"event_type": STATUS, "stage": stage, "text": line, "seq": self._seq}
        )


def build(model: Any, emit: Callable[[dict[str, Any]], None]) -> StatusNarrator:
    """The LLM status narrator for one turn (the kernel's ``adaptive.status: llm``)."""
    return StatusNarrator(model, emit)


__all__ = [
    "STAGES",
    "STATUS",
    "StatusNarrator",
    "StatusOut",
    "build",
    "conversation_so_far",
]
