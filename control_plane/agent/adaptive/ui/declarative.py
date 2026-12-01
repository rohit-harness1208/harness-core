"""The declarative door of the UI pipeline: surface in, checked artifact out.

``UiPipeline.process`` hands a request here when it is (or evolves) a
``declarative`` artifact. The surface is normalized, validated against the
client's catalog (all violations at once, each with its fix), and committed to
the same ``ArtifactBook`` as html and react cards (its ``source`` is the
canonical JSON text), so versions, in-place updates, ``mutates`` and the
two-live-cards limit behave identically. Nothing renders and nothing runs here.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Mapping, Optional

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.declarative import (
    Catalog,
    DeclarativeError,
    apply_ops,
    canonical,
    normalize,
    validate,
)
from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.domain.ui_artifact import (
    ArtifactBook,
    ArtifactError,
    UiArtifact,
)

KIND = "declarative"
#: request fields a declarative request may carry
FIELDS = frozenset({"artifact_id", "kind", "source", "patches", "mutates"})


def parse_surface(artifact: UiArtifact) -> dict[str, Any]:
    """The canonical surface stored in a declarative artifact."""
    return json.loads(artifact.source)


def wants_declarative(
    raw: Mapping[str, Any], book: ArtifactBook, default_id: Optional[str]
) -> bool:
    """True for an explicit ``kind: declarative`` or a patch/replace of one."""
    if raw.get("kind") == KIND:
        return True
    if raw.get("kind") not in (None, ""):
        return False
    for key in ("artifact_id", "mutates"):
        value = raw.get(key, default_id if key == "artifact_id" else None)
        live = book.get(value) if isinstance(value, str) else None
        if live is not None and live.kind == KIND:
            return True
    return False


class DeclarativeStage:
    def __init__(
        self,
        design: Optional[DesignSystem],
        book: ArtifactBook,
        tools: Optional[Callable[[], Iterable[str]]] = None,
    ) -> None:
        self.design = design
        self.book = book
        #: names of the tools an action may target (None: not checked)
        self.tools = tools

    @property
    def catalog(self) -> Optional[Catalog]:
        return self.design.catalog if self.design and self.design.has_catalog else None

    def check(
        self, raw: Mapping[str, Any], default_id: Optional[str]
    ) -> tuple[Optional[Any], Optional[dict[str, Any]], list[Violation]]:
        """``(draft, surface, violations)``; a draft only when nothing is wrong."""
        catalog = self.catalog
        if catalog is None:
            return (
                None,
                None,
                [
                    Violation(
                        "no_catalog",
                        "no component catalog was supplied for this session",
                        "use html (if allowed) or answer in text",
                    )
                ],
            )
        unknown = sorted(set(raw) - FIELDS)
        if unknown:
            return (
                None,
                None,
                [
                    Violation(
                        "artifact_request",
                        f"unknown fields {unknown}",
                        f"allowed: {sorted(FIELDS)}",
                    )
                ],
            )
        artifact_id = raw.get("artifact_id", default_id)
        mutates = raw.get("mutates")
        own = self.book.get(artifact_id) if isinstance(artifact_id, str) else None
        base = own or (self.book.get(mutates) if isinstance(mutates, str) else None)
        if base is not None and base.kind != KIND:
            base = None if "source" in raw else base
        has_source, has_patches = "source" in raw, "patches" in raw
        if has_source == has_patches:
            return (
                None,
                None,
                [
                    Violation(
                        "artifact_request",
                        "send exactly one of 'source' (the full surface) or 'patches' (operations)",
                        "patches need a live declarative surface to edit",
                    )
                ],
            )
        try:
            if has_patches:
                if base is None or base.kind != KIND:
                    return (
                        None,
                        None,
                        [
                            Violation(
                                "artifact_request",
                                "patches need an existing declarative surface (none to edit)",
                                "send the full 'source' with kind 'declarative' first",
                            )
                        ],
                    )
                surface = apply_ops(
                    parse_surface(base), raw["patches"], result_for=self._result
                )
            else:
                surface = normalize(raw["source"], catalog.id)
        except DeclarativeError as error:
            return None, None, [Violation("surface_patch", error.message, error.hint)]
        surface["catalog"] = catalog.id
        tools = self.tools() if self.tools else None
        found = validate(surface, catalog, tools=tools)
        if found:
            return None, surface, found
        try:
            draft = self.book.resolve(
                {
                    "artifact_id": artifact_id,
                    "kind": KIND,
                    "source": canonical(surface),
                    **({"mutates": mutates} if mutates is not None else {}),
                },
                default_id,
            )
        except ArtifactError as error:
            return (
                None,
                surface,
                [Violation("artifact_request", error.message, error.hint)],
            )
        return draft, surface, []

    def _result(self, tool: str) -> Any:
        return self.book.tool_results.get(tool)


__all__ = ["DeclarativeStage", "KIND", "parse_surface", "wants_declarative"]
