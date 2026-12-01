"""In-memory ``ToolStore`` (tests, dev, the default of the runtime plug)."""

from __future__ import annotations

from typing import Optional

from control_plane.agent.adaptive.domain.events import Envelope
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import Clock
from control_plane.agent.adaptive.store.base import LogBackedStore


class MemoryToolStore(LogBackedStore):
    def __init__(
        self,
        clock: Clock,
        keys: Optional[KeyRing] = None,
        *,
        incremental: bool = False,
    ) -> None:
        super().__init__(clock, keys, incremental=incremental)
        self._logs: dict[str, list[Envelope]] = {}

    def _read(self, scope: Scope) -> list[Envelope]:
        return list(self._logs.get(scope.key, ()))

    def _persist(self, scope: Scope, envelopes: list[Envelope]) -> None:
        self._logs.setdefault(scope.key, []).extend(envelopes)


__all__ = ["MemoryToolStore"]
