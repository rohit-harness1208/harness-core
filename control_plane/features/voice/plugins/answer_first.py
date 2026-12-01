"""The ``answer_first`` voice plugin: answer first, build the card behind it.

A voice handoff normally returns when the whole agent turn is over, so the caller waits for the card to be
built before hearing the answer. When the agent says its answer as text and then goes on working (calls the
tool that builds a card), that text is already the answer: this watches the turn's events and hands it over
the moment the agent has finished saying it, while the turn carries on in the background.

When a presenter is building the card beside the agent (``adaptive_background`` events), the agent's
final text counts as the answer too: nothing it says after that is waiting on the card.

What counts as that text is structural, not worded: assistant text that comes after at least one tool
result, that is not marked as the turn's final answer, and after which the stream goes quiet (the agent is
now writing a tool call). The turn's real final answer is marked ``final_answer`` by the model's own
stream, so a turn that simply ends never produces an early answer and returns as before.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable, Mapping, Optional

from control_plane.features.voice.plugins.base import CallScope, VoicePlugin

#: how long the stream stays quiet after the agent's text before that text is taken as said
SETTLE_S = 0.35
#: a one-word preamble is not an answer
MIN_CHARS = 12
#: the end of a sentence: . ! or ? (and any closing quote or bracket), then a space or line break
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+")
#: a sentence shorter than this ("Dr.", "No.") is joined to the next one before it is spoken
MIN_SENTENCE = 12


def _blocks(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    data = ((item.get("message") or {}).get("data")) or {}
    content = data.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in (content or []) if isinstance(b, Mapping)]


class EarlyAnswer:
    """Feed it the turn's events with ``observe``; ``future`` resolves with the answer text, once."""

    def __init__(
        self,
        *,
        settle_s: float = SETTLE_S,
        min_chars: int = MIN_CHARS,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        on_sentence: Optional[Callable[[str], None]] = None,
    ) -> None:
        #: handed each finished sentence of the answer as the model writes it (None: only the whole)
        self._on_sentence = on_sentence
        #: how much of the text being written has been handed to ``on_sentence`` already
        self._said = 0
        self.streamed = False
        self._loop = loop or asyncio.get_running_loop()
        self.future: asyncio.Future[str] = self._loop.create_future()
        self._settle, self._min = settle_s, min_chars
        self._results = 0
        self._buf: list[str] = []
        self._final = False
        #: work running beside the answer (a card being built): the answer need not wait for it
        self._background = 0
        self._timer: Optional[asyncio.TimerHandle] = None

    def observe(self, item: Any) -> None:
        if not isinstance(item, Mapping) or self.future.done():
            return
        kind = item.get("event_type")
        if kind in ("message_start", "tool_result"):
            self._flush()  # whatever text was being written has ended
            self._final = False
            if kind == "tool_result":
                self._results += 1
        elif kind == "adaptive_background":
            self._background += 1 if item.get("state") == "started" else -1
            self._background = max(self._background, 0)
            if self._buf and self._results and (not self._final or self._background):
                self._arm()
        elif kind == "content_delta":
            for block in _blocks(item):
                if block.get("phase") == "final_answer":
                    self._final = True
                if block.get("text"):
                    self._buf.append(str(block["text"]))
            self._stream()
            if self._buf and self._results and (not self._final or self._background):
                self._arm()
        elif kind in ("workflow_complete", "workflow_error"):
            self._stop_timer()  # the turn ended: no early answer now (what was written is kept)

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def cancel(self) -> None:
        self._stop_timer()
        self._buf.clear()

    def _arm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = self._loop.call_later(self._settle, self._flush)

    def _stream(self) -> None:
        """Hand over each sentence that has just been finished (once the agent has its data)."""
        if self._on_sentence is None or not self._results:
            return
        text = "".join(self._buf)
        start = self._said
        for match in _SENTENCE_END.finditer(text, start):
            sentence = text[start : match.end()].strip()
            if len(sentence) < MIN_SENTENCE:
                continue  # "Dr." and the like: take the next sentence with it
            self.streamed = True
            self._said = start = match.end()
            self._on_sentence(sentence)

    def remainder(self) -> str:
        """What of the answer being written has not been handed to ``on_sentence`` yet."""
        return "".join(self._buf)[self._said :].strip()

    def _flush(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        text = self.remainder()
        self._buf.clear()
        self._said = 0
        if (
            text
            and (not self._final or self._background)
            and self._results
            and len(text) >= self._min
        ):
            if not self.future.done():
                self.future.set_result(text)


class StreamedAnswer(EarlyAnswer):
    """An ``EarlyAnswer`` that also speaks the answer a sentence at a time, as the model writes it, so the
    caller hears the first sentence while the rest is still being written. The sentences go out in order
    through ``say``; ``finish`` waits for them and returns what is left to say."""

    def __init__(
        self,
        say: Callable[[str], Awaitable[None]],
        clean: Callable[[str], str] = lambda text: text,
        **kw: Any,
    ) -> None:
        self._say, self._clean = say, clean
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        super().__init__(on_sentence=self._queue.put_nowait, **kw)
        self._worker = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        while True:
            sentence = await self._queue.get()
            try:
                await self._say(self._clean(sentence))
            except Exception:  # a sentence that cannot be sent never breaks the answer
                pass
            finally:
                self._queue.task_done()

    async def finish(self) -> str:
        """Every sentence is out; what has not been spoken yet (may be empty)."""
        await self._queue.join()
        return self._clean(self.remainder()) if self.remainder() else ""

    def cancel(self) -> None:
        super().cancel()
        self._worker.cancel()


class AnswerFirst(VoicePlugin):
    """Speak the answer the agent has said once it goes on to build the card."""

    name = "answer_first"

    def observer(self, call: CallScope, delegation: Any) -> Optional[EarlyAnswer]:
        return EarlyAnswer()


class StreamAnswer(VoicePlugin):
    """Speak the answer a sentence at a time as the agent writes it, and the rest when it is done."""

    name = "stream_answer"

    def observer(self, call: CallScope, delegation: Any) -> Optional[StreamedAnswer]:
        say = getattr(delegation, "say", None)
        if say is None:
            return EarlyAnswer()  # nothing to speak through: answer first, as before
        return StreamedAnswer(say, call.spoken)


__all__ = [
    "AnswerFirst",
    "EarlyAnswer",
    "MIN_CHARS",
    "SETTLE_S",
    "StreamAnswer",
    "StreamedAnswer",
]
