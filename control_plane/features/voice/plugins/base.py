"""The voice-turn plugin port: how a call's delegated question can be answered faster or better.

A live voice call hands the agent a question (a delegation) and speaks what comes back. What happens
around that turn is a set of plugins, chosen by name in the client's ``config.yaml``
(``voice_plugins``) and resolved by the kernel like the runtime and the sandbox are:

- ``ready_ack``: tells the speaker at once that the backend is on it, so it does not improvise.
- ``answer_first``: speaks the answer the agent has said while the card is still being built.
- ``speculate``: starts the turn on what the caller has said so far, so the answer is ready
  when the question is handed over (and never runs a write until it is).

A plugin is a plain class with optional hooks; the call knows nothing of any of them. They see the
call through a ``CallScope`` (start a turn, keep per-call state) and never import the connector.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Protocol

from control_plane.agent import speculation as _speculation

Sink = Callable[[Any], Awaitable[None]]


@dataclass(frozen=True)
class Utterance:
    """What the caller has said, so far, once they paused."""

    #: the latest thing the caller said (one turn), as recognised
    text: str
    #: the call so far as "User: ..." / "Assistant: ..." lines
    transcript: str
    #: how many turns the caller has had; with ``text`` it identifies the question
    index: int

    @property
    def key(self) -> str:
        return question_key(self.text, self.index)


def question_key(text: str, index: int) -> str:
    """The identity of a question: its words (case and punctuation aside) and which turn it is."""
    words = "".join(c if c.isalnum() else " " for c in (text or "").lower()).split()
    return f"{index}:{' '.join(words)}"


class Running:
    """One agent turn for a voice question, its events fanned out to whoever is attached.

    A speculative turn runs with its writes held (``agent.speculation``) and its events kept; once the
    question is confirmed ``attach`` adopts it: the held calls go ahead and the kept events replay, in
    order, to the sinks. ``drop`` ends a turn whose question changed.
    """

    def __init__(
        self,
        key: str,
        start: Callable[[Sink], Awaitable[str]],
        *,
        speculative: bool = False,
    ) -> None:
        self.key = key
        self.speculation = _speculation.Speculation() if speculative else None
        self._sinks: list[Sink] = []
        self._kept: list[Any] = []
        self._attached = not speculative
        token = _speculation.begin(self.speculation) if self.speculation else None
        try:
            self.turn: asyncio.Future[str] = asyncio.ensure_future(start(self._emit))
        finally:
            if token is not None:
                _speculation.end(token)

    @property
    def failed(self) -> bool:
        return self.turn.done() and (
            self.turn.cancelled() or self.turn.exception() is not None
        )

    async def _emit(self, item: Any) -> None:
        if not self._attached:
            self._kept.append(item)
            return
        for sink in list(self._sinks):
            await sink(item)

    async def attach(self, sinks: list[Sink]) -> None:
        """Hand the turn's events to ``sinks`` (all it did so far first) and let it run for real."""
        self._sinks = list(sinks)
        if self.speculation is not None:
            self.speculation.adopt()
        while self._kept:
            item = self._kept.pop(0)
            for sink in self._sinks:
                await sink(item)
        self._attached = True

    def drop(self) -> None:
        if self.speculation is not None:
            self.speculation.drop()
        self.turn.cancel()


class Observer(Protocol):
    """Watches a turn's events; ``future`` resolves with text to speak before the turn ends."""

    future: asyncio.Future

    def observe(self, item: Any) -> None: ...

    def cancel(self) -> None: ...


@dataclass
class CallScope:
    """What a plugin may use of the running call."""

    #: start the agent's turn on a question; ``speculative`` holds its writes until adopted
    start: Callable[..., Running]
    #: a text as a spoken reply (markdown stripped, one line)
    spoken: Callable[[str], str] = lambda text: text
    #: per-call scratch space, one dict per plugin name
    _state: dict[str, dict] = field(default_factory=dict)

    def state(self, plugin: str) -> dict:
        return self._state.setdefault(plugin, {})


class VoicePlugin:
    """Base class: every hook is optional and does nothing."""

    name = ""
    #: the plugin needs the adaptive add-on (the kernel refuses to start without it)
    needs_adaptive = False

    async def acknowledge(self, call: CallScope, delegation: Any) -> None:
        """A question was just handed over (before anything else happens to it)."""

    def on_utterance(self, call: CallScope, utterance: Utterance) -> None:
        """The caller paused; this is what they have said so far."""

    def claim(self, call: CallScope, delegation: Any) -> Optional[Running]:
        """A turn this plugin already started for exactly this question (None: run a new one)."""
        return None

    def observer(self, call: CallScope, delegation: Any) -> Optional[Observer]:
        """Something to watch this delegation's turn with."""
        return None

    def end(self, call: CallScope) -> None:
        """The call ended: let go of anything still running for it."""


__all__ = [
    "CallScope",
    "Observer",
    "Running",
    "Sink",
    "Utterance",
    "VoicePlugin",
    "question_key",
]
