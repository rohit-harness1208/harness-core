"""The ``tool`` meta-tool's registry-scale behaviour, with no new tool.

``RegistryForge`` wraps the ``Forge`` (same ``handle``/``writes`` surface, so
``ForgeTool`` is unchanged apart from reading its ``extension``) and adds, only
when the matching config is on:

- discovery: with a large catalog ``list`` returns a capped listing, and
  ``list(query=...)`` ranks by intent through the ``ToolRetriever`` port;
  ``read(name)`` of a tool that is not bound loads its schema into the working
  set (callable next round);
- governance filter: tools hidden until enabled are not listed or loaded;
- artifacts: ``read(artifact=ref, offset, limit, fields)`` reads back an
  oversize result that was kept out of the context;
- ``registry(view=...)``: read-only metrics, usage, pending decisions, stale
  entries, author feedback and experiments. Decisions (enable, approve, reject,
  archive, experiments) are NOT here: only a person acts, through
  ``RegistryAdmin``.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import (
    AdaptiveError,
    InvalidRequest,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.shaping import clean_fields, shape, window
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.forge import Forge
from control_plane.agent.adaptive.ports import ArtifactRef, ArtifactStore
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.index import ToolRetriever
from control_plane.agent.adaptive.registry.policy import RegistryPolicy
from control_plane.agent.adaptive.registry.reports import VIEWS, RegistryReports

ON_DEMAND_NOTE = (
    " This catalog is large and only a few tools are bound to you. Find a tool "
    "by intent with tool(op='list', query='what you need'), load it with "
    "tool(op='read', name=...), and call it from your next step."
)
PROJECTION_NOTE = (
    " Tools accept an optional return_fields (list of field paths such as "
    "'items[].name'); ask only for the fields you need and the rest is "
    "trimmed, with a note of what was left out."
)
ARTIFACT_NOTE = (
    " A result too large for the context says 'full output kept as artifact:...': "
    "read it back with tool(op='read', artifact='artifact:...', offset, limit, "
    "fields)."
)
REGISTRY_NOTE = (
    " op='registry' (view: metrics, usage, pending, stale, feedback, experiments) "
    "shows how the registry is used and doing; it is read-only."
)


@dataclasses.dataclass(frozen=True)
class ForgeExtension:
    """What the extension adds to the ``tool`` schema (read by ``ForgeTool``)."""

    ops: tuple[str, ...] = ()
    properties: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    description: str = ""


def extension_for(config: RegistryConfig, *, readable: bool) -> ForgeExtension:
    props: dict[str, Any] = {}
    text = ""
    ops: tuple[str, ...] = ()
    if config.on_demand:
        text += ON_DEMAND_NOTE
        props["limit"] = {"type": "integer", "description": "list/registry: most rows"}
    if readable:
        text += ARTIFACT_NOTE
        props.update(
            {
                "artifact": {
                    "type": "string",
                    "description": "read: an artifact ref to read back",
                },
                "offset": {
                    "type": "integer",
                    "description": "read artifact: start character",
                },
                "fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "read artifact: JSON field paths to keep",
                },
            }
        )
    if config.projection:
        text += PROJECTION_NOTE
    if config.registry_op:
        text += REGISTRY_NOTE
        ops = ("registry",)
        props["view"] = {
            "type": "string",
            "enum": list(VIEWS),
            "description": "registry: which report",
        }
        props.setdefault(
            "limit", {"type": "integer", "description": "list/registry: most rows"}
        )
    return ForgeExtension(ops, props, text)


def signature(version: ToolVersion) -> str:
    """``a*, b, c`` (required marked), the cheapest useful view of a schema."""
    schema = version.args_schema
    required = set(schema.get("required") or [])
    return ", ".join(
        f"{key}{'*' if key in required else ''}"
        for key in (schema.get("properties") or {})
    )


class RegistryForge:
    def __init__(
        self,
        forge: Forge,
        *,
        config: RegistryConfig,
        policy: RegistryPolicy,
        reports: RegistryReports,
        retriever: Optional[ToolRetriever] = None,
        artifacts: Optional[ArtifactStore] = None,
    ) -> None:
        self.forge = forge
        self.config, self.policy, self.reports = config, policy, reports
        self.retriever, self.artifacts = retriever, artifacts
        self.extension = extension_for(
            config, readable=artifacts is not None and config.readable_artifacts
        )

    @property
    def writes(self) -> bool:
        return self.forge.writes

    async def peek(self, name: Any, *, latest: bool = False) -> Optional[dict]:
        """A tool's headline facts for the event stream (the forge's own)."""
        return await self.forge.peek(name, latest=latest)

    # ---------- entry ----------

    async def handle(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        op = raw.get("op") if isinstance(raw, Mapping) else None
        try:
            if op == "registry" and self.config.registry_op:
                return await self._registry(raw)
            if (
                op == "read"
                and "artifact" in raw
                and self.extension.properties.get("artifact")
            ):
                return await self._artifact(raw)
            if op == "list" and (self.config.governs or self.config.on_demand):
                return await self._list(raw)
            if op == "read" and (self.config.on_demand or self.config.governs):
                loaded = await self._load(raw)
                if loaded is not None:
                    return loaded
        except AdaptiveError as error:
            return {"ok": False, "op": op, "error": error.to_dict()}
        except Exception as error:  # fail closed, never crash the turn
            return {
                "ok": False,
                "op": op,
                "error": {
                    "code": "internal_error",
                    "message": f"the registry failed ({type(error).__name__})",
                    "hint": "retry once; if it persists use list/read as before",
                },
            }
        return await self.forge.handle(raw)

    # ---------- discovery ----------

    async def _fresh_catalog(self) -> dict[str, ToolVersion]:
        await self.policy.select(await self.reports.layers())
        return self.policy.catalog

    def _row(self, version: ToolVersion, bound: set[str]) -> dict[str, Any]:
        return {
            "name": version.name,
            "summary": version.summary,
            "params": signature(version),
            "bound": version.name in bound,
        }

    async def _list(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        catalog = await self._fresh_catalog()
        hidden = self.policy.hidden
        query = str(raw.get("query", "")).strip()
        cap = max(
            1, min(int(raw.get("limit") or self.config.list_cap), self.config.list_cap)
        )
        if not self.policy.on_demand_active:
            plain = {k: v for k, v in raw.items() if k != "limit"}
            result = await self.forge.handle(plain)  # small catalog: today's listing
            if result.get("ok") and hidden:
                result["tools"] = [
                    t for t in result["tools"] if t["name"] not in hidden
                ]
                result["count"] = len(result["tools"])
                result["awaiting_approval"] = len(hidden)
            return result
        bound = set(self.policy.bound())
        if query:
            if self.retriever is not None:
                hits = await self.retriever.search(
                    query, catalog, min(cap, max(self.config.retrieve_k, 1))
                )
                rows = [
                    self._row(catalog[h.name], bound) for h in hits if h.name in catalog
                ]
            else:
                needle = query.lower()
                rows = [
                    self._row(v, bound)
                    for n, v in sorted(catalog.items())
                    if needle in n or needle in v.description.lower()
                ][:cap]
            note = (
                "load one with tool(op='read', name=...) then call it next step"
                if rows
                else "no match; try other words"
            )
        else:
            rows = [self._row(catalog[n], bound) for n in self.policy.bound()][:cap]
            note = (
                f"{len(catalog)} tools exist and only {len(rows)} are bound; "
                "search with tool(op='list', query='what you need')"
            )
        out: dict[str, Any] = {
            "ok": True,
            "op": "list",
            "tools": rows,
            "count": len(rows),
            "total": len(catalog),
            "note": note,
        }
        if hidden:
            out["awaiting_approval"] = len(hidden)
        return out

    async def _load(self, raw: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        name = raw.get("name")
        catalog = await self._fresh_catalog()
        if not isinstance(name, str):
            return None
        if name in self.policy.hidden:
            raise ToolNotFound(
                f"{name!r} exists but is not enabled yet",
                hint="an owner must enable it; use tool(op='list', query=...) for others",
            )
        if not self.policy.on_demand_active or "version" in raw or name not in catalog:
            return None  # the forge answers (or says "no such tool")
        if name in self.policy.bound():
            return None  # already bound: full read (code, history) as before
        self.policy.load(name)
        version = catalog[name]
        return {
            "ok": True,
            "op": "read",
            "loaded": True,
            "tool": {
                "name": name,
                "version": version.number,
                "description": version.description,
                "args_schema": version.args_schema,
            },
            "note": "loaded into your tools; call it by name from your next step "
            "(read it again for its code)",
        }

    # ---------- artifacts ----------

    async def _artifact(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        if self.artifacts is None:
            raise InvalidRequest("no artifact store in this session")
        ref = str(raw["artifact"]).removeprefix("artifact:").split(" ")[0].strip()
        try:
            found: ArtifactRef = await self.artifacts.find(ref)
            text = await self.artifacts.get(found)
        except KeyError:
            raise ToolNotFound(
                f"no artifact {raw['artifact']!r}",
                hint="copy the ref from the result note exactly",
            )
        fields = clean_fields(raw.get("fields"))
        if fields:
            shaped = shape(text, fields)
            body: dict[str, Any] = window(
                shaped.text, int(raw.get("offset") or 0), int(raw.get("limit") or 4000)
            )
            body["projected"] = shaped.projected
        else:
            body = window(
                text, int(raw.get("offset") or 0), int(raw.get("limit") or 4000)
            )
        return {
            "ok": True,
            "op": "read",
            "artifact": f"artifact:{found.sha256[:12]}",
            **body,
        }

    # ---------- registry ----------

    async def _registry(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        view = raw.get("view", "metrics")
        if view not in VIEWS:
            raise InvalidRequest(f"unknown view {view!r}", hint=f"views: {list(VIEWS)}")
        name = raw.get("name")
        body = await self.reports.view_named(
            view, name if isinstance(name, str) else None, int(raw.get("limit") or 20)
        )
        return {
            "ok": True,
            "op": "registry",
            "view": view,
            **json.loads(json.dumps(body, default=str)),
        }


__all__ = ["ForgeExtension", "RegistryForge", "extension_for", "signature"]
