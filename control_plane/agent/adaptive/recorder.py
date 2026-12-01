"""Records events in the fail-closed order the harness needs.

- ``intend``: append BEFORE acting; if the append fails the caller must not act.
- ``record``: append AFTER an effect happened; a failure never turns a success
  into a failure: the event is held and retried with the next append (the log
  is idempotent by event id, so a retry can not duplicate).
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.events import Actor, Event, EventBody
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import IdGen, Scrubber, ToolStore


class Recorder:
    #: Caps for what a trace keeps of a call (learning reads these).
    MAX_ARGS_CHARS = 2_000
    MAX_OUTPUT_CHARS = 1_500

    def __init__(
        self,
        store: ToolStore,
        scope: Scope,
        actor: Actor,
        ids: IdGen,
        *,
        capture: bool = False,
        scrubber: Optional[Scrubber] = None,
    ) -> None:
        self.store = store
        self.scope = scope
        self.actor = actor
        self.ids = ids
        #: keep call arguments and output previews in the log (off by default:
        #: the log then holds hashes and short summaries only)
        self.capture = capture
        self.scrubber = scrubber
        self._held: list[Event] = []
        #: (tool, version hash, error message) -> consecutive identical failures
        self.failure_streaks: dict[tuple[str, str, str], int] = {}

    def cap_args(self, args: Mapping[str, Any]) -> Optional[dict]:
        """A JSON copy of ``args`` when capturing and it fits, else None."""
        if not self.capture:
            return None
        try:
            text = json.dumps(args, sort_keys=True, default=str)
        except (TypeError, ValueError):
            return None
        if self.scrubber is not None:
            text = self.scrubber.scrub(text)
            try:
                json.loads(text)
            except ValueError:
                return {"_scrubbed": text[: self.MAX_ARGS_CHARS]}
        if len(text) > self.MAX_ARGS_CHARS:
            return {"_truncated": text[: self.MAX_ARGS_CHARS]}
        return json.loads(text)

    def cap_text(self, text: str) -> str:
        """``text`` cut to the output cap when capturing, else empty."""
        if not self.capture:
            return ""
        if self.scrubber is not None:
            text = self.scrubber.scrub(text)
        return text[: self.MAX_OUTPUT_CHARS]

    @property
    def held(self) -> int:
        return len(self._held)

    def event(self, body: EventBody) -> Event:
        return Event(self.ids.new_id(), body)

    async def intend(self, body: EventBody) -> Event:
        """Append ``body`` (and anything held); raises if the log refuses."""
        event = self.event(body)
        batch = [*self._held, event]
        await self.store.append(self.scope, batch, actor=self.actor)
        self._held.clear()
        return event

    async def record(self, body: EventBody) -> Optional[Event]:
        """Append ``body``; on failure hold it for the next append. Never raises."""
        event = self.event(body)
        batch = [*self._held, event]
        try:
            await self.store.append(self.scope, batch, actor=self.actor)
        except Exception:
            self._held.append(event)
            return None
        self._held.clear()
        return event

    async def flush(self) -> bool:
        """Retry held events; True when none are left."""
        if not self._held:
            return True
        try:
            await self.store.append(self.scope, list(self._held), actor=self.actor)
        except Exception:
            return False
        self._held.clear()
        return True


__all__ = ["Recorder"]
