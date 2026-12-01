"""The adaptive runtime's stream events (contract: ``CONTRACT.md``).

Pure builders for ``adaptive_tool``, ``adaptive_catalog``, ``ui_artifact`` and
the phase-2 ``adaptive_approval_request``, and ``WireEmitter``, which reads the
runtime's existing stream events and says which adaptive events follow them:

- a ``tool_result`` of the ``tool`` meta-tool carries the facts in its
  ``additional_kwargs["adaptive_event"]`` (set by ``ForgeTool``): one
  ``adaptive_tool`` event;
- a ``tool_result`` carrying a checked ``ui_artifact`` (a tool's output
  contract): one ``ui_artifact`` event, forwarded as is;
- a ``tool_result`` of a created tool that returned an ``html_card`` (with
  ``additional_kwargs["adaptive_call"]``): one ``ui_artifact`` event. The
  post-run ``html_card`` is still emitted by the orchestration, unchanged.

Existing events are never altered; the emitter only adds.
"""

from __future__ import annotations

import re
import time
from typing import Any, Iterable, Mapping, Optional

from control_plane.agent.adaptive.design import DesignSystem

_VAR = re.compile(r"var\(\s*--([\w-]+)")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _base(kind: str, session_id: Optional[str], run_id: Optional[str]) -> dict:
    return {
        "event_type": kind,
        "timestamp": _now_ms(),
        "session_id": session_id,
        "run_id": run_id,
    }


def tokens_used(source: str, design: Optional[DesignSystem] = None) -> list[str]:
    """Sorted token names a card references (``var(--name)``), limited to the
    design system's when one is supplied."""
    found = set(_VAR.findall(source or ""))
    if design is not None and not design.empty:
        found &= design.token_names
    return sorted(found)


def adaptive_tool_event(
    facts: Mapping[str, Any], session_id: Optional[str], run_id: Optional[str]
) -> dict[str, Any]:
    return {
        **_base("adaptive_tool", session_id, run_id),
        "op": facts.get("op"),
        "tool": facts.get("tool"),
        "outcome": facts.get("outcome", "ok"),
        "reason": facts.get("reason"),
    }


def catalog_event(
    tools: Iterable[Mapping[str, Any]], session_id: Optional[str], run_id: Optional[str]
) -> dict[str, Any]:
    return {
        **_base("adaptive_catalog", session_id, run_id),
        "tools": [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "version": t.get("version"),
                "status": t.get("status", "active"),
            }
            for t in tools
        ],
    }


def ui_artifact_event(
    *,
    artifact_id: str,
    source: str,
    version: int,
    mutates: bool,
    design: Optional[DesignSystem],
    session_id: Optional[str],
    run_id: Optional[str],
    kind: str = "html",
) -> dict[str, Any]:
    return {
        **_base("ui_artifact", session_id, run_id),
        "artifact_id": artifact_id,
        "kind": kind,
        "source": source,
        "tokens_used": tokens_used(source, design),
        "version": version,
        "mutates": mutates,
    }


def approval_request_event(
    *,
    approval_id: str,
    tool: Mapping[str, Any],
    capabilities: Iterable[str],
    summary: str,
    expires_at: int,
    session_id: Optional[str],
    run_id: Optional[str],
) -> dict[str, Any]:
    """Phase 2 placeholder: the shape is fixed now, nothing emits it yet."""
    return {
        **_base("adaptive_approval_request", session_id, run_id),
        "approval_id": approval_id,
        "tool": dict(tool),
        "capabilities": list(capabilities),
        "summary": summary,
        "expires_at": expires_at,
    }


def _kwargs(event: Mapping[str, Any]) -> Mapping[str, Any]:
    data = (event.get("message") or {}).get("data") or {}
    kwargs = data.get("additional_kwargs")
    return kwargs if isinstance(kwargs, Mapping) else {}


class WireEmitter:
    """Adaptive events that follow each runtime stream event of one run."""

    def __init__(
        self,
        session_id: Optional[str],
        run_id: Optional[str],
        design: Optional[DesignSystem] = None,
    ) -> None:
        self.session_id, self.run_id, self.design = session_id, run_id, design
        self._rendered: set[str] = set()

    def _approval(
        self, facts: Mapping[str, Any], asked: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The ``adaptive_approval_request`` for a version the forge parked in
        ``pending_approval`` (the desk's record, bound to the content hash)."""
        shown = facts.get("tool")
        tool = shown if isinstance(shown, Mapping) else {}
        caps = [str(c) for c in asked.get("capabilities") or []]
        hosts = [str(h) for h in asked.get("hosts") or []]
        needs = len(asked.get("needs") or ()) or 1
        summary = (
            f"Approve tool {tool.get('name')} v{tool.get('version')}? "
            f"It uses {', '.join(caps) or 'no risky capability'}"
            + (f" on {', '.join(hosts)}" if hosts else "")
            + f" and needs {needs} approver(s)."
        )
        return approval_request_event(
            approval_id=str(asked["id"]),
            tool={
                "name": tool.get("name"),
                "version": tool.get("version"),
                "hash": asked.get("hash") or "",
            },
            capabilities=caps,
            summary=summary,
            expires_at=int(time.time() * 1000) + int(asked.get("expires_in_ms") or 0),
            session_id=self.session_id,
            run_id=self.run_id,
        )

    def after(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        if event.get("event_type") != "tool_result":
            return []
        kwargs = _kwargs(event)
        out: list[dict[str, Any]] = []
        facts = kwargs.get("adaptive_event")
        if isinstance(facts, Mapping):
            out.append(adaptive_tool_event(facts, self.session_id, self.run_id))
            asked = facts.get("approval")
            if isinstance(asked, Mapping) and asked.get("id"):
                out.append(self._approval(facts, asked))
        shown = kwargs.get("ui_artifact")
        if isinstance(shown, Mapping) and shown.get("closed"):
            out.append(
                {
                    **_base("ui_artifact_closed", self.session_id, self.run_id),
                    "artifact_id": shown["closed"],
                }
            )
        elif isinstance(shown, Mapping) and shown.get("artifact_id"):
            # the checked artifact of a tool's ``ui_artifact`` output: already
            # versioned, tokenised and, when it evolves one, carrying
            # ``mutates`` (the id) -- forwarded as is
            out.append({**_base("ui_artifact", self.session_id, self.run_id), **shown})
            self._rendered.add(str(shown["artifact_id"]))
        call, card = kwargs.get("adaptive_call"), kwargs.get("html_card")
        if isinstance(call, Mapping) and isinstance(card, str) and card:
            name, version = str(call.get("tool")), int(call.get("version") or 1)
            revision = int(call.get("revision") or 1)
            out.append(
                ui_artifact_event(
                    artifact_id=name,
                    source=card,
                    version=version,
                    mutates=revision > 1 or name in self._rendered,
                    design=self.design,
                    session_id=self.session_id,
                    run_id=self.run_id,
                )
            )
            self._rendered.add(name)
        return out


__all__ = [
    "WireEmitter",
    "adaptive_tool_event",
    "approval_request_event",
    "catalog_event",
    "tokens_used",
    "ui_artifact_event",
]
