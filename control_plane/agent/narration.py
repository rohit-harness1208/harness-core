"""Progress for a voice call while the agent works.

The speaker (GPT-Live) says "On it" by itself, then waits for the agent. A lookup or an
analysis can take ten seconds or more, and silence on a call feels broken. While the agent
runs, a ``Narrator`` tells the speaker what the agent is doing, as plain facts; the speaker
puts it in its own words, or says nothing when it would not help (it paraphrases, and
chooses what is worth saying).

Nothing is forced on the agent and nothing here knows a tool or a domain: the facts come
from the run's own tool-call events, nothing is sent while the work is quick, lines are
spaced and capped, and a plain "still working" fact fills a long silence. The note asks the
speaker not to claim the work is nearly done, which the speaker would otherwise do. The
final answer is never narrated: the delegation result carries it.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Awaitable, Callable, Optional

from libs.logging.logging import get_logger

logger = get_logger(__name__)

Say = Callable[[str], Awaitable[None]]

#: how the speaker is told: facts, in its own words, no promises about timing
NOTE = (
    "Progress for the caller (say it naturally in your own words only if it helps, and "
    "do not say or imply that it is almost done): {fact}."
)

_WORDS = re.compile(r"[_\-.]+")


def humanize(name: str) -> str:
    return " ".join(_WORDS.sub(" ", name).split())


def tool_fact(item: dict) -> str:
    """What a ``tool_call`` event says the agent is doing, as a fact ('' if none)."""
    data = ((item.get("message") or {}).get("data")) or {}
    calls = data.get("tool_calls") or []
    call = calls[0] if calls and isinstance(calls[0], dict) else {}
    name = str(call.get("name") or "")
    if not name:
        return ""
    args = call.get("args") if isinstance(call.get("args"), dict) else {}
    detail = " ".join(
        humanize(str(args[k])) for k in ("op", "name") if isinstance(args.get(k), str)
    )
    return f"the assistant is using {humanize(name)}" + (
        f" ({detail})" if detail else ""
    )


class Narrator:
    """Turns the agent's event stream into a few progress notes for the speaker."""

    def __init__(
        self,
        say: Optional[Say],
        *,
        delay_s: float = 5.0,
        min_gap_s: float = 6.0,
        quiet_s: float = 10.0,
        max_notes: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._say = say
        self._delay = delay_s
        self._min_gap = min_gap_s
        self._quiet = quiet_s
        self._max = max_notes
        self._clock = clock
        self._began = clock()
        self._last = clock()
        self._sent = 0
        self._watch: Optional[asyncio.Task] = None

    @property
    def sent(self) -> int:
        return self._sent

    async def observe(self, item: Any) -> None:
        """One event of the agent's run (the orchestration's ``on_event``)."""
        if self._say is None or not isinstance(item, dict):
            return
        if item.get("event_type") != "tool_call":
            return
        fact = tool_fact(item)
        now = self._clock()
        if (
            fact
            and now - self._began >= self._delay
            and now - self._last >= self._min_gap
        ):
            await self._speak(fact)

    def start(self) -> None:
        """Fill a long silence while the agent works (call inside a running loop)."""
        if self._say is not None and self._watch is None:
            self._watch = asyncio.get_running_loop().create_task(self._silence())

    async def stop(self) -> None:
        if self._watch is not None:
            self._watch.cancel()
            await asyncio.gather(self._watch, return_exceptions=True)
            self._watch = None

    async def _silence(self) -> None:
        while self._sent < self._max:
            wait = max(self._quiet - (self._clock() - self._last), 0)
            await asyncio.sleep(wait if wait else 0.05)
            if self._clock() - self._last >= self._quiet:
                await self._speak("the assistant is still working on it")

    async def _speak(self, fact: str) -> None:
        if self._sent >= self._max or self._say is None:
            return
        self._sent += 1
        self._last = self._clock()
        logger.info("[narration] note %d: %s", self._sent, fact)
        try:
            await self._say(NOTE.format(fact=fact))
        except Exception:  # narration never fails the turn
            pass


__all__ = ["NOTE", "Narrator", "humanize", "tool_fact"]
