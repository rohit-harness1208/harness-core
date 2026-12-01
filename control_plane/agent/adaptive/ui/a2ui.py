"""Adapter: a declarative surface to A2UI v1.0 agent-to-renderer messages.

Primary source: the A2UI v1.0 specification (a2ui.org/specification/v1.0-a2ui/,
``specification/versions.json`` marks it "current"; JSON schemas in
``specification/v1_0/json``). Every message built here is validated against the
official ``agent_to_renderer.json`` (with a catalog generated from the client's own
catalog, ``ui/a2ui_catalog.py``) by ``tests/.../standards/test_a2ui_v1.py``.

Mapping (our canonical surface is already A2UI-shaped: flat components, one ``root``):

- surface id = artifact id; ``catalogId`` = the client's catalog id;
- first version: ONE ``createSurface`` carrying ``components`` and ``dataModel``
  (v1.0 "single-message UI instantiation"; the renderer applies the data first);
- later versions: ``updateComponents`` with only the new or changed components and
  ``updateDataModel`` (``path: "/"``) when data changed;
- a version that REMOVES a component: v1.0 has no component-removal message, so the
  surface is deleted and created again in full (``deleteSurface`` then
  ``createSurface``; creating over a live surface is an ``INTEGRITY_ERROR``);
- bindings ``{"path": "/x"}`` become ``{"@path": "/x"}``; a literal key that starts
  with ``@`` is escaped with a second ``@`` (spec: ``@@path``);
- component: ``{"id", "component", <props flat>}``; the ``children`` slot is the id
  list; another slot is a list of ids, or one id when the catalog says ``max: 1``;
  an event becomes the prop of that name holding the spec's ``Action``
  ``{"event": {"name", "context"}}``.

Not covered (stays in the native ``ui_artifact``): our action table (what an action does
is host side), ``theme`` (v1.0 REMOVED it: a ``createSurface`` with ``theme`` is
invalid), ``sendDataModel`` (off), function calls (``@call``) and ``checks`` (our
surface model has no function expressions), template child lists, ``@accessibility``,
the ``callRendererFunction``/``agentFunctionResponse`` messages, and the renderer's
``error`` message.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.declarative import (
    DEFAULT_SLOT,
    Catalog,
    is_binding,
)

A2UI_VERSION = "1.0"
RESERVED = frozenset({"id", "component"})


def dynamic(value: Any) -> Any:
    """Our value (literal or ``{"path"}`` binding) as an A2UI v1.0 dynamic value."""
    if is_binding(value):
        return {"@path": value["path"]}
    if isinstance(value, Mapping):
        return {
            (f"@{k}" if str(k).startswith("@") else str(k)): dynamic(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [dynamic(v) for v in value]
    return value


def component(node: Mapping[str, Any], catalog: Optional[Catalog]) -> dict[str, Any]:
    out: dict[str, Any] = {"id": node["id"], "component": node["component"]}
    for name, value in (node.get("props") or {}).items():
        if name not in RESERVED:
            out[name] = dynamic(value)
    spec = catalog.get(node["component"]) if catalog else None
    for slot, ids in (node.get("slots") or {}).items():
        single = False
        if spec is not None and slot != DEFAULT_SLOT:
            found = spec.slot(slot)
            single = found is not None and found.max == 1
        out[slot] = ids[0] if single and ids else list(ids)
    for event, body in (node.get("actions") or {}).items():
        out[event] = {
            "event": {
                "name": body["action"],
                "context": {
                    k: dynamic(v) for k, v in (body.get("context") or {}).items()
                },
            }
        }
    return out


def _create(
    artifact_id: str, surface: Mapping[str, Any], comps: list[dict[str, Any]]
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "surfaceId": artifact_id,
        "catalogId": surface.get("catalog") or "catalog",
        "components": comps,
    }
    if surface.get("data"):
        body["dataModel"] = surface["data"]
    return {"version": A2UI_VERSION, "createSurface": body}


def surface_messages(
    artifact_id: str,
    surface: Mapping[str, Any],
    *,
    previous: Optional[Mapping[str, Any]] = None,
    catalog: Optional[Catalog] = None,
) -> list[dict[str, Any]]:
    """The messages that bring a renderer from ``previous`` (None: nothing shown)
    to ``surface``."""
    comps = [component(n, catalog) for n in surface.get("components", [])]
    if previous is None:
        return [_create(artifact_id, surface, comps)]
    before = {n["id"]: component(n, catalog) for n in previous.get("components", [])}
    if set(before) - {c["id"] for c in comps}:
        return [delete_message(artifact_id), _create(artifact_id, surface, comps)]
    out: list[dict[str, Any]] = []
    changed = [c for c in comps if before.get(c["id"]) != c]
    if changed:
        out.append(
            {
                "version": A2UI_VERSION,
                "updateComponents": {"surfaceId": artifact_id, "components": changed},
            }
        )
    if previous.get("data") != surface.get("data"):
        out.append(
            {
                "version": A2UI_VERSION,
                "updateDataModel": {
                    "surfaceId": artifact_id,
                    "path": "/",
                    "value": surface.get("data") or {},
                },
            }
        )
    return out


def delete_message(artifact_id: str) -> dict[str, Any]:
    return {"version": A2UI_VERSION, "deleteSurface": {"surfaceId": artifact_id}}


__all__ = ["A2UI_VERSION", "component", "delete_message", "dynamic", "surface_messages"]
