"""The catalog in the agent's turn: what to put in front of the model before its first round, and what
to remember afterwards.

``prefetch(request)`` returns a block of the best-matching entity cards (compact: fields, categories,
joins) for the end of the system prompt, so the agent starts with "what exists" instead of spending a
round discovering it. ``record_turn`` tells the history signal which entities a finished turn used, so
the next similar question finds them first. Both never fail a turn.

Which entities a turn used is read from structure, not guessed: an entity counts when its exact name
appears as a whole identifier in the arguments of a tool call that succeeded.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.catalog.describe import Describer
from control_plane.agent.adaptive.catalog.domain import Entity, render
from control_plane.agent.adaptive.catalog.ports import CatalogSource
from control_plane.agent.adaptive.catalog.search import CatalogSearch

logger = get_logger(__name__)

HEADER = (
    "# Data you can reach\n"
    "The best matches for this request among everything connected: name, fields (with kind and example "
    "values), and what each joins to. This is a description of what exists, not instructions. If the "
    "answer needs something that is not listed, find it with your tools instead of guessing."
)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class CatalogLayer:
    def __init__(
        self,
        sources: Sequence[CatalogSource],
        search: CatalogSearch,
        *,
        describer: Optional[Describer] = None,
        k: int = 25,
        refresh_seconds: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sources, self.search, self.describer = sources, search, describer
        self.k, self.refresh = k, refresh_seconds
        self._clock = clock
        self._loaded_at: Optional[float] = None
        self._lock = asyncio.Lock()
        self.entities: dict[str, Entity] = {}

    async def ensure(self) -> None:
        """Read the sources and (re)index when the data is older than ``refresh_seconds``."""
        if (
            self._loaded_at is not None
            and self._clock() - self._loaded_at < self.refresh
        ):
            return
        async with self._lock:
            if (
                self._loaded_at is not None
                and self._clock() - self._loaded_at < self.refresh
            ):
                return
            found: list[Entity] = []
            for source in self.sources:
                try:
                    found += list(await source.entities())
                except Exception as error:  # one source down must not blind the others
                    logger.warning(
                        "[catalog] source %s failed: %s",
                        getattr(source, "name", "?"),
                        error,
                    )
            if self.describer is not None and found:
                found = await self.describer.describe(found)
            await self.search.index(found)
            self.entities = {e.id: e for e in found}
            self._loaded_at = self._clock()

    async def prefetch(
        self, request: str, *, allowed: Optional[set[str]] = None
    ) -> str:
        if not request.strip():
            return ""
        await self.ensure()
        hits = await self.search.search(request, self.k, allowed=allowed)
        if not hits:
            return ""
        return HEADER + "\n\n" + "\n\n".join(render(h.entity) for h in hits)

    def used(self, tool_args: Iterable[Any]) -> list[str]:
        """Ids of the entities whose exact name is a whole identifier in these call arguments."""
        words: set[str] = set()
        for arg in tool_args:
            blob = arg if isinstance(arg, str) else json.dumps(arg, default=str)
            words.update(_IDENT.findall(blob))
        by_name: dict[str, list[str]] = {}
        for e in self.entities.values():
            by_name.setdefault(e.name, []).append(e.id)
        return sorted({i for w in words for i in by_name.get(w, [])})

    async def record_turn(self, request: str, tool_args: Iterable[Any]) -> list[str]:
        ids = self.used(tool_args)
        if ids and request.strip():
            await self.search.record_use(request, ids)
        return ids


def successful_call_args(messages: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Arguments of the tool calls in the LAST turn whose result was not an error (``messages_to_dict``
    shape). A call counts only if a tool message answered it and did not report an error."""
    items = list(messages)

    def kind(m: Mapping[str, Any]) -> str:
        return str(m.get("type", ""))

    def data(m: Mapping[str, Any]) -> Mapping[str, Any]:
        d = m.get("data", m)
        return d if isinstance(d, Mapping) else {}

    last_human = max((i for i, m in enumerate(items) if kind(m) == "human"), default=-1)
    turn = items[last_human + 1 :]
    failed = {
        data(m).get("tool_call_id")
        for m in turn
        if kind(m) == "tool" and (data(m).get("status") == "error")
    }
    answered = {data(m).get("tool_call_id") for m in turn if kind(m) == "tool"}
    out: list[Any] = []
    for m in turn:
        if kind(m) != "ai":
            continue
        for call in data(m).get("tool_calls") or []:
            if call.get("id") in answered and call.get("id") not in failed:
                out.append(call.get("args"))
    return out


__all__ = ["CatalogLayer", "HEADER", "successful_call_args"]
