"""Response projection: the model names the fields it needs, code trims the rest.

Pure. A tool result that is JSON can be cut to the requested paths before it
reaches the model. ``shape`` never invents or reorders data: it keeps the
requested paths (dot paths; ``[]`` after a key is allowed and ignored, a list
is walked element by element), reports what it dropped (top-level keys with
their sizes) and which requested paths matched nothing, so the model can ask
again. A result that is not JSON, or a request with no fields, is returned
untouched. Size caps and spilling an oversize result to an artifact are the
invoker's job, after shaping.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Optional, Sequence

#: most paths one call may ask for, and the longest accepted path
MAX_FIELDS = 40
MAX_PATH_CHARS = 120


@dataclasses.dataclass(frozen=True)
class Shaped:
    text: str
    #: True when a projection was applied
    projected: bool
    original_chars: int
    note: str = ""


def _tree(paths: Sequence[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path in paths:
        node = root
        parts = [p.removesuffix("[]") for p in path.split(".") if p.strip()]
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            if last:
                node[part] = None  # the whole value
            else:
                child = node.get(part, {})
                node[part] = child if isinstance(child, dict) else None
                if node[part] is None:  # a shorter path already took everything
                    break
                node = node[part]
    return root


def _apply(value: Any, tree: Optional[dict[str, Any]], seen: set[str], at: str) -> Any:
    if tree is None:
        return value
    if isinstance(value, list):
        return [_apply(item, tree, seen, at) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, sub in tree.items():
            if key in value:
                seen.add(f"{at}{key}")
                out[key] = _apply(value[key], sub, seen, f"{at}{key}.")
        return out
    return value


def _leaves(tree: dict[str, Any], at: str = "") -> list[str]:
    paths: list[str] = []
    for key, sub in tree.items():
        paths += [f"{at}{key}"] if sub is None else _leaves(sub, f"{at}{key}.")
    return paths


def _size(value: Any) -> int:
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    )


def clean_fields(fields: Any) -> tuple[str, ...]:
    """The usable paths of a model-supplied ``fields`` value (strings only)."""
    if not isinstance(fields, (list, tuple)):
        return ()
    paths = [
        f.strip()
        for f in fields
        if isinstance(f, str) and f.strip() and len(f) <= MAX_PATH_CHARS
    ]
    return tuple(dict.fromkeys(paths))[:MAX_FIELDS]


def shape(text: str, fields: Sequence[str]) -> Shaped:
    """``text`` projected to ``fields`` when it is JSON; else unchanged."""
    original = len(text)
    paths = clean_fields(list(fields))
    if not paths:
        return Shaped(text, False, original)
    try:
        value = json.loads(text)
    except ValueError:
        return Shaped(
            text, False, original, "return_fields ignored: the result is not JSON"
        )
    if not isinstance(value, (dict, list)):
        return Shaped(text, False, original, "return_fields ignored: not an object")
    tree = _tree(paths)
    seen: set[str] = set()
    kept = _apply(value, tree, seen, "")
    missing = [p for p in _leaves(tree) if p not in seen]
    note: dict[str, Any] = {"kept": sorted(seen), "original_chars": original}
    top = (
        value
        if isinstance(value, dict)
        else (value[0] if value and isinstance(value[0], dict) else {})
    )
    omitted = {k: _size(v) for k, v in top.items() if k not in tree}
    if omitted:
        note["omitted_fields"] = dict(
            sorted(omitted.items(), key=lambda kv: -kv[1])[:20]
        )
    if isinstance(value, list):
        note["items"] = len(value)
    if missing:
        note["not_found"] = missing
    out = json.dumps(
        {"result": kept, "_projection": note},
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return Shaped(out, True, original)


def window(text: str, offset: int = 0, limit: int = 4000) -> dict[str, Any]:
    """A slice of ``text`` for reading a stored artifact back in pieces."""
    offset = max(0, int(offset))
    limit = max(1, min(int(limit), 20_000))
    chunk = text[offset : offset + limit]
    end = offset + len(chunk)
    return {
        "content": chunk,
        "offset": offset,
        "length": len(chunk),
        "total": len(text),
        "next_offset": end if end < len(text) else None,
    }


__all__ = ["MAX_FIELDS", "Shaped", "clean_fields", "shape", "window"]
