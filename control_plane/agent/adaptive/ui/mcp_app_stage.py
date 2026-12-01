"""The MCP Apps door of the UI pipeline: a ``kind: "mcp_app"`` request in, a checked
draft (or every violation with its fix) out.

``UiPipeline.process`` hands a request here when it is (or evolves) an ``mcp_app``
artifact. The source is parsed (``mcp_apps.parse_source``), checked against the HOST's
``McpAppPolicy`` (``mcp_apps_check.check``) and committed to the same ``ArtifactBook`` as
every other card (its ``source`` is the canonical JSON text), so versions, in-place
updates and the two-live-cards limit are identical. Nothing runs or renders here.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Optional

from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.domain.ui_artifact import (
    ArtifactBook,
    ArtifactError,
    Draft,
)
from control_plane.agent.adaptive.ui.mcp_apps import KIND, McpAppError, parse_source
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy, check

FIELDS = frozenset({"artifact_id", "kind", "source", "mutates"})


def wants_mcp_app(
    raw: Mapping[str, Any], book: ArtifactBook, default_id: Optional[str]
) -> bool:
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


class McpAppStage:
    def __init__(
        self,
        book: ArtifactBook,
        policy: Optional[McpAppPolicy] = None,
        tools: Optional[Callable[[], Iterable[str]]] = None,
    ) -> None:
        self.book = book
        self.policy = policy or McpAppPolicy()
        #: names of the tools a View may be allowed to call (None: not checked)
        self.tools = tools

    def check(
        self, raw: Mapping[str, Any], default_id: Optional[str]
    ) -> tuple[Optional[Draft], list[Violation]]:
        unknown = sorted(set(raw) - FIELDS)
        if unknown:
            return None, [
                Violation(
                    "artifact_request",
                    f"unknown fields {unknown}",
                    f"allowed: {sorted(FIELDS)} (send the full 'source'; mcp_app has no patches)",
                )
            ]
        if "source" not in raw:
            return None, [
                Violation(
                    "artifact_request",
                    "send the full 'source' (an HTML document or {html, csp?, permissions?, "
                    "prefersBorder?, tools?})",
                )
            ]
        try:
            spec = parse_source(raw["source"])
        except McpAppError as error:
            return None, [Violation("mcp_app_html", error.message, error.hint)]
        found = check(spec, self.policy, self.tools() if self.tools else None)
        if found:
            return None, found
        try:
            draft = self.book.resolve(
                {
                    "artifact_id": raw.get("artifact_id", default_id),
                    "kind": KIND,
                    "source": spec.to_source(),
                    **({"mutates": raw["mutates"]} if raw.get("mutates") else {}),
                },
                default_id,
            )
        except ArtifactError as error:
            return None, [Violation("artifact_request", error.message, error.hint)]
        return draft, []


__all__ = ["FIELDS", "McpAppStage", "wants_mcp_app"]
