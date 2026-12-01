"""Starter tools a client ships as data (``SeedCatalog``).

A seed is a ``tool(op=create)`` request (name, description, args_schema, code,
needs, capabilities, tests) in a JSON file. The harness installs them in the
tenant's scope through the same gate every created tool passes (so a bad seed
is rejected and reported, never served), once per process; unchanged seeds are
no-ops and a changed seed becomes a new version. Users see them like any
tenant tool and may shadow one by creating their own.

Client-provided ``BaseTool``s are a different thing and need nothing here: they
are bound before created tools and their names are reserved (see ``Toolbelt``).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Sequence


class SeedCatalog(ABC):
    """The socket a client pack registers to ship starter tools."""

    @abstractmethod
    def tools(self, tenant_id: str) -> Sequence[Mapping[str, Any]]:
        """``create`` requests for the tenant's starter tools."""


class FileSeedCatalog(SeedCatalog):
    """Seeds from a JSON file: a list of ``create`` requests, or
    ``{"tools": [...]}``. The ``op`` key is optional."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def tools(self, tenant_id: str) -> Sequence[Mapping[str, Any]]:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items = raw.get("tools") if isinstance(raw, Mapping) else raw
        if not isinstance(items, list):
            raise ValueError(f"{self.path}: expected a list of tool specs")
        return [dict(item) for item in items if isinstance(item, Mapping)]


__all__ = ["FileSeedCatalog", "SeedCatalog"]
