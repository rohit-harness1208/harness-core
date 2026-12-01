"""Data by reference: the results of the agent's data tools, kept per conversation under short handles,
so a card can show them without the model copying them into its source.

A tool result that is JSON (a table ``{columns, rows}``, a list, an object) is kept as ``r1``, ``r2`` ...
and the model is told the handle. A card then asks for ``data: {name: "r2"}`` and its source reads
``DATA.name``; the pipeline appends the real values as one JSON literal. The model writes the layout
and nothing else, so the cost of a card no longer grows with the rows it shows. Pure; no client names.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any, Mapping, Optional, Sequence

MAX_RESULTS = 12
MAX_ROWS = 1000
MAX_CHARS = 120_000
MARK = "// @data"


class DataRefError(ValueError):
    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message, self.hint = message, hint


def text_of(content: Any) -> str:
    """The text of a tool message's content (a string or a list of text blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "".join(
            b.get("text", "") if isinstance(b, Mapping) else str(b) for b in content
        )
    return ""


def rows_as_objects(value: Any) -> Any:
    """``{columns, rows}`` -> a list of row objects; anything else unchanged."""
    if (
        isinstance(value, Mapping)
        and isinstance(value.get("columns"), list)
        and isinstance(value.get("rows"), list)
    ):
        cols = [str(c) for c in value["columns"]]
        return [
            dict(zip(cols, r)) if isinstance(r, (list, tuple)) else r
            for r in value["rows"]
        ]
    return value


class ResultBook:
    """The last results of the conversation's data tools, by handle."""

    def __init__(self, cap: int = MAX_RESULTS) -> None:
        self.cap = cap
        self._items: OrderedDict[str, tuple[str, Any]] = OrderedDict()
        self._n = 0

    def add(self, tool: str, content: Any) -> Optional[str]:
        """Keep ``content`` when it is a JSON result worth showing; returns its handle (or None)."""
        try:
            parsed = json.loads(text_of(content))
        except (TypeError, ValueError):
            return None
        if not isinstance(parsed, (dict, list)):
            return None
        if isinstance(parsed, Mapping) and parsed.get("ok") is False:
            return None  # an error is not data
        value = rows_as_objects(parsed)
        if (
            isinstance(value, Mapping)
            and isinstance(value.get("ok"), bool)
            and "rows" not in value
        ):
            value = {k: v for k, v in value.items() if k != "ok"}
        self._n += 1
        handle = f"r{self._n}"
        self._items[handle] = (tool, value)
        while len(self._items) > self.cap:
            self._items.popitem(last=False)
        return handle

    def items(self) -> list[tuple[str, str, Any]]:
        """Every kept result, oldest first, as (handle, tool, value)."""
        return [(h, tool, value) for h, (tool, value) in self._items.items()]

    def note(self, handle: str) -> str:
        """The line the model reads after a result: its handle and shape."""
        tool, value = self._items[handle]
        if isinstance(value, list):
            shape = f"{len(value)} rows" + (
                f", fields {', '.join(list(value[0])[:12])}"
                if value and isinstance(value[0], Mapping)
                else ""
            )
        elif isinstance(value, Mapping):
            shape = "fields " + ", ".join(list(value)[:12])
        else:
            shape = type(value).__name__
        return f"[result {handle} from {tool}: {shape}]"

    def resolve(self, refs: Any) -> dict[str, Any]:
        """``{name: handle}`` -> ``{name: value}``; refuses unknown handles, bad names and size."""
        if not isinstance(refs, Mapping) or not refs:
            raise DataRefError(
                "data must be an object {name: result handle}",
                "e.g. data: {rows: 'r1'}",
            )
        out: dict[str, Any] = {}
        for name, handle in refs.items():
            if not (isinstance(name, str) and name.isidentifier()):
                raise DataRefError(
                    f"data name {name!r} is not an identifier",
                    "use a plain name like rows",
                )
            if handle not in self._items:
                raise DataRefError(
                    f"no result {handle!r} in this conversation",
                    f"known: {', '.join(self._items) or 'none yet; run a data tool first'}",
                )
            value = self._items[handle][1]
            if isinstance(value, list) and len(value) > MAX_ROWS:
                raise DataRefError(
                    f"{handle} has {len(value)} rows; a card shows at most {MAX_ROWS}",
                    "aggregate or limit the query, then bind that result",
                )
            out[name] = value
        if len(json.dumps(out, default=str)) > MAX_CHARS:
            raise DataRefError(
                "the bound data is too large for a card", "aggregate it first"
            )
        return out


def literal(data: Mapping[str, Any]) -> str:
    """The block appended to a card's source: the data as one inert JSON literal (ASCII only)."""
    return (
        f"\n{MARK}\nconst DATA = {json.dumps(data, ensure_ascii=True, default=str)};\n"
    )


def strip_literal(source: str) -> tuple[str, bool]:
    """``(source without a previously appended data block, whether there was one)``."""
    i = source.rfind(f"\n{MARK}\n")
    return (source[:i], True) if i >= 0 else (source, False)


__all__ = [
    "DataRefError",
    "MARK",
    "ResultBook",
    "literal",
    "rows_as_objects",
    "strip_literal",
    "text_of",
]
