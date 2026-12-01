"""File-backed ``ToolStore`` (dev): one JSONL log per scope under a root.

Layout: ``<root>/<sha256(tenant/user)[:40]>/events.jsonl`` (plus ``scope.json``
saying whose it is). Tenant and user are in every key; the directory name is a
hash, so an id can never be a path. Single-process: appends are serialised by
the store's lock, and each append is flushed and fsynced. A malformed line or a
broken chain is refused (``IntegrityError``), never skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import Envelope
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import Clock
from control_plane.agent.adaptive.store.base import LogBackedStore


class FileToolStore(LogBackedStore):
    def __init__(
        self, root: Path | str, clock: Clock, keys: Optional[KeyRing] = None
    ) -> None:
        super().__init__(clock, keys)
        self.root = Path(root)

    def _dir(self, scope: Scope) -> Path:
        return self.root / hashlib.sha256(scope.key.encode()).hexdigest()[:40]

    def scopes(self) -> list[Scope]:
        """Every scope with a log under the root (read from each ``scope.json``)."""
        found = []
        for marker in sorted(self.root.glob("*/scope.json")):
            data = json.loads(marker.read_text(encoding="utf-8"))
            found.append(Scope(data["tenant"], data["user"]))
        return found

    def _read(self, scope: Scope) -> list[Envelope]:
        path = self._dir(scope) / "events.jsonl"
        if not path.exists():
            return []
        envelopes = []
        with path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as error:
                    raise IntegrityError(
                        f"event log line {number} is not valid JSON",
                        hint="the stored log is damaged; it is refused",
                    ) from error
                envelopes.append(Envelope.from_dict(data))
        return envelopes

    def _persist(self, scope: Scope, envelopes: list[Envelope]) -> None:
        directory = self._dir(scope)
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / "scope.json"
        if not marker.exists():
            marker.write_text(
                json.dumps({"tenant": scope.tenant_id, "user": scope.user_id}),
                encoding="utf-8",
            )
        with (directory / "events.jsonl").open("a", encoding="utf-8") as handle:
            for envelope in envelopes:
                handle.write(json.dumps(envelope.to_dict(), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


__all__ = ["FileToolStore"]
