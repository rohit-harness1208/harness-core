"""Audience scoping for flashcard config entries (metric tiles and sections).

An entry may carry ``sub_tas``: the sleeves it is shown to. No ``sub_tas`` key means
the entry is shared by everyone. A scoped entry is returned only when the viewer's
sleeve is positively known and listed, so a viewer who could not be resolved gets the
shared entries and nothing sleeve-specific. That is the same fail-closed polarity as
``FeedDef.visible_to_sub_tas`` on the prompt side.

Pure and tenant-agnostic: a tenant whose config never uses ``sub_tas`` is unaffected,
whatever scope its provider resolves.

Copied from ``libs/tenant_contract/card_scope.py``. Unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

SUB_TAS_KEY = "sub_tas"


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def _allowed(entry: Dict[str, Any]) -> Optional[frozenset]:
    """The sleeves an entry is limited to, or None when it is shared.

    A bare string counts as one sleeve (not as its characters), and an explicit empty
    list means nobody: a half-edited config must not widen to "shared".
    """
    if SUB_TAS_KEY not in entry:
        return None
    raw = entry[SUB_TAS_KEY]
    items: Iterable[Any] = [raw] if isinstance(raw, str) else (raw or [])
    return frozenset(_norm(s) for s in items if str(s).strip())


def filter_for_scope(
    entries: Iterable[Dict[str, Any]], scope: Optional[str]
) -> List[Dict[str, Any]]:
    """Entries visible to a viewer in ``scope``; a new list, input untouched."""
    viewer = _norm(scope) if isinstance(scope, str) and scope.strip() else None
    visible: List[Dict[str, Any]] = []
    for entry in entries:
        allowed = _allowed(entry)
        if allowed is None or (viewer is not None and viewer in allowed):
            visible.append(entry)
    return visible
