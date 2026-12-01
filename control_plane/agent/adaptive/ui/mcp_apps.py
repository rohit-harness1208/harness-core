"""MCP Apps, host-neutral server side: ``ui://`` resources for tools the agent created.

Primary source: the MCP Apps extension, SEP-1865 (github.com/modelcontextprotocol/
ext-apps, ``specification/2026-01-26/apps.mdx``, status Stable; JSON schema
``src/generated/schema.json`` of ``@modelcontextprotocol/ext-apps``). Extension id
``io.modelcontextprotocol/ui``, MIME ``text/html;profile=mcp-app``.

A tool the agent created returns ``extra_kwargs.ui_artifact = {"kind": "mcp_app",
"source": <html document | {html, csp?, permissions?, prefersBorder?, tools?}>}``.
After the gates (``mcp_apps_check.py``) it is a live artifact; this module exposes it
as the spec says, and never as anything else:

- a resource ``ui://adaptive/<artifact_id>`` (``resources/list`` entry and
  ``resources/read`` content, MIME ``text/html;profile=mcp-app``, ``_meta.ui`` with
  ``csp`` / ``permissions`` / ``prefersBorder`` only);
- tool linkage ``_meta.ui = {resourceUri, visibility}`` on the producing tool;
- the CSP a host must send for it (the spec's restrictive default when ``csp`` is
  omitted; declared domains only otherwise, never loosened) and the sandbox attributes;
- the View-to-host bridge (``mcp_apps_bridge.py``).

Only offered to a client that negotiated the extension (``client_supports``): any other
client gets the tool as a plain text tool.

The host half in the browser (iframe, sandbox proxy on a second origin, ``postMessage``
transport) has a reference harness in ``tests/.../standards/mcp_host`` (run in headless
Chromium). ``domain`` (dedicated origin) is accepted only when the HOST approves it
(``McpAppPolicy.allowed_domains``; the format is host-defined per the spec); display modes
other than ``inline`` only when the host policy lists them; ``tool-input-partial`` is
``AppBridge.tool_input_partial``. Not done: ``resources/list_changed`` notifications.
Pure stdlib.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import InvalidRequest
from control_plane.agent.adaptive.domain.ui_artifact import ArtifactBook, UiArtifact

EXTENSION_ID = "io.modelcontextprotocol/ui"
MIME_TYPE = "text/html;profile=mcp-app"
PROTOCOL_VERSION = "2026-01-26"
SERVER_ID = "adaptive"
URI_PREFIX = f"ui://{SERVER_ID}/"
KIND = "mcp_app"
VISIBILITY = ("model", "app")
PERMISSION_NAMES = ("camera", "microphone", "geolocation", "clipboardWrite")
CSP_FIELDS = ("connectDomains", "resourceDomains", "frameDomains", "baseUriDomains")
#: spec: "Restrictive Default" when ``ui.csp`` is omitted (``base-uri``, ``frame-src``
#: and ``object-src`` come from the sandbox-proxy rules of the same section)
DEFAULT_CSP = (
    "default-src 'none'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' data:; "
    "connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'self'"
)
SANDBOX = "allow-scripts allow-same-origin"
_PERMISSION_POLICY = {
    "camera": "camera",
    "microphone": "microphone",
    "geolocation": "geolocation",
    "clipboardWrite": "clipboard-write",
}


class McpAppError(InvalidRequest):
    """The MCP App source or request is malformed."""

    code = "mcp_app_error"


@dataclasses.dataclass(frozen=True)
class McpAppSpec:
    html: str
    csp: Mapping[str, Sequence[str]] = dataclasses.field(default_factory=dict)
    permissions: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    prefers_border: Optional[bool] = None
    #: dedicated sandbox origin requested (``_meta.ui.domain``; host-approved only)
    domain: str = ""
    #: created tools the View may call (``tools/call``; visibility ``app``)
    tools: tuple[str, ...] = ()
    description: str = ""
    #: any other key the author sent (refused by the gate, never silently dropped)
    extra: tuple[str, ...] = ()

    def ui_meta(self) -> dict[str, Any]:
        """``_meta.ui`` of the resource (``UIResourceMeta``)."""
        meta: dict[str, Any] = {}
        if self.csp:
            meta["csp"] = {k: list(v) for k, v in self.csp.items() if v}
        if self.permissions:
            meta["permissions"] = {k: {} for k in self.permissions}
        if self.prefers_border is not None:
            meta["prefersBorder"] = self.prefers_border
        if self.domain:
            meta["domain"] = self.domain
        return meta

    def to_source(self) -> str:
        body: dict[str, Any] = {"html": self.html}
        if self.csp:
            body["csp"] = {k: list(v) for k, v in self.csp.items()}
        if self.permissions:
            body["permissions"] = {k: {} for k in self.permissions}
        if self.prefers_border is not None:
            body["prefersBorder"] = self.prefers_border
        if self.domain:
            body["domain"] = self.domain
        if self.tools:
            body["tools"] = list(self.tools)
        if self.description:
            body["description"] = self.description
        return json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )


_FIELDS = frozenset(
    {"html", "csp", "permissions", "prefersBorder", "domain", "tools", "description"}
)


def parse_source(source: Any) -> McpAppSpec:
    """The authoring or stored form as a spec; ``McpAppError`` when not parseable.
    Semantic checks (what is allowed) are ``mcp_apps_check.check``."""
    raw = source
    if isinstance(source, str):
        text = source.lstrip()
        if text.startswith("{"):
            try:
                raw = json.loads(source)
            except ValueError as error:
                raise McpAppError(f"source is not valid JSON: {error}") from error
        else:
            raw = {"html": source}
    if not isinstance(raw, Mapping):
        raise McpAppError("source must be an HTML document or an object with 'html'")
    html = raw.get("html")
    if not isinstance(html, str) or not html.strip():
        raise McpAppError("'html' must be a non-empty string")
    csp = raw.get("csp") or {}
    permissions = raw.get("permissions") or {}
    tools = raw.get("tools") or ()
    if not isinstance(csp, Mapping) or not isinstance(permissions, Mapping):
        raise McpAppError("'csp' and 'permissions' must be objects")
    if not isinstance(tools, (list, tuple)) or not all(
        isinstance(t, str) for t in tools
    ):
        raise McpAppError("'tools' must be a list of tool names")
    border = raw.get("prefersBorder")
    if border is not None and not isinstance(border, bool):
        raise McpAppError("'prefersBorder' must be a boolean")
    clean_csp: dict[str, tuple[str, ...]] = {}
    for key, value in csp.items():
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(v, str) for v in value
        ):
            raise McpAppError(f"csp.{key} must be a list of strings")
        clean_csp[str(key)] = tuple(value)
    domain = raw.get("domain")
    if domain is not None and not isinstance(domain, str):
        raise McpAppError("'domain' must be a string")
    description = raw.get("description")
    return McpAppSpec(
        html=html,
        csp=clean_csp,
        permissions={str(k): v for k, v in permissions.items()},
        prefers_border=border,
        domain=domain or "",
        tools=tuple(tools),
        description=description if isinstance(description, str) else "",
        extra=tuple(sorted(set(raw) - _FIELDS)),
    )


def spec_of(artifact: UiArtifact) -> McpAppSpec:
    return parse_source(artifact.source)


# ------------------------------------------------------------------ uris


def resource_uri(artifact_id: str) -> str:
    return URI_PREFIX + artifact_id


def artifact_id_of(uri: Any) -> Optional[str]:
    if (
        isinstance(uri, str)
        and uri.startswith(URI_PREFIX)
        and len(uri) > len(URI_PREFIX)
    ):
        return uri[len(URI_PREFIX) :]
    return None


# ------------------------------------------------------- negotiation, CSP


def client_supports(capabilities: Any) -> bool:
    """Did the MCP client advertise the extension with our MIME type (SEP-1724
    ``capabilities.extensions``, spec "Client<>Server Capability Negotiation")?"""
    if not isinstance(capabilities, Mapping):
        return False
    ext = (capabilities.get("extensions") or {}).get(EXTENSION_ID)
    mimes = ext.get("mimeTypes") if isinstance(ext, Mapping) else None
    return isinstance(mimes, (list, tuple)) and MIME_TYPE in mimes


def server_extensions() -> dict[str, Any]:
    """What this server adds to its ``capabilities`` (SEP-1724)."""
    return {"extensions": {EXTENSION_ID: {"mimeTypes": [MIME_TYPE]}}}


def csp_header(csp: Optional[Mapping[str, Sequence[str]]] = None) -> str:
    """The Content-Security-Policy a host sends for a View: the spec's restrictive
    default, plus only the declared (and already host-approved) domains. No
    ``unsafe-eval``, no wildcard host, no ``http:``."""
    if not csp or not any(csp.get(k) for k in CSP_FIELDS):
        return DEFAULT_CSP
    resource = " ".join(csp.get("resourceDomains") or ())
    connect = " ".join(csp.get("connectDomains") or ()) or "'none'"
    frames = " ".join(csp.get("frameDomains") or ()) or "'none'"
    base = " ".join(csp.get("baseUriDomains") or ()) or "'self'"
    extra = f" {resource}" if resource else ""
    return "; ".join(
        [
            "default-src 'none'",
            f"script-src 'self' 'unsafe-inline'{extra}",
            f"style-src 'self' 'unsafe-inline'{extra}",
            f"img-src 'self' data:{extra}",
            f"font-src 'self'{extra}",
            f"media-src 'self' data:{extra}",
            f"connect-src {connect}",
            f"frame-src {frames}",
            "object-src 'none'",
            f"base-uri {base}",
        ]
    )


def permission_policy(permissions: Optional[Mapping[str, Any]]) -> str:
    """The iframe ``allow`` attribute for granted ``permissions`` ('' when none)."""
    return "; ".join(
        _PERMISSION_POLICY[name]
        for name in PERMISSION_NAMES
        if name in (permissions or {})
    )


# ------------------------------------------------- resources and tool meta


def tool_meta(
    artifact_id: str, visibility: Sequence[str] = VISIBILITY
) -> dict[str, Any]:
    """``_meta`` of the producing tool: ``McpUiToolMeta``."""
    return {
        "ui": {"resourceUri": resource_uri(artifact_id), "visibility": list(visibility)}
    }


class McpAppsEndpoint:
    """The MCP-server view of a conversation's live ``mcp_app`` artifacts: what
    ``resources/list``, ``resources/read`` and ``tools/list`` answer. Dict in, dict
    out (the MCP SDK or any transport does the framing)."""

    def __init__(self, book: ArtifactBook) -> None:
        self.book = book

    def _apps(self) -> list[UiArtifact]:
        return [a for a in self.book.live if a.kind == KIND]

    def list_resources(self) -> list[dict[str, Any]]:
        out = []
        for artifact in self._apps():
            spec = spec_of(artifact)
            entry: dict[str, Any] = {
                "uri": resource_uri(artifact.artifact_id),
                "name": artifact.artifact_id,
                "mimeType": MIME_TYPE,
            }
            if spec.description:
                entry["description"] = spec.description
            meta = spec.ui_meta()
            if meta:
                entry["_meta"] = {"ui": meta}
            out.append(entry)
        return out

    def read_resource(self, uri: Any) -> dict[str, Any]:
        """``resources/read`` result; ``McpAppError`` (-32002) for anything that is not a
        live app of this conversation."""
        ident = artifact_id_of(uri)
        artifact = self.book.get(ident) if ident else None
        if artifact is None or artifact.kind != KIND:
            raise McpAppError(f"resource not found: {uri!r}", hint="code -32002")
        spec = spec_of(artifact)
        content: dict[str, Any] = {
            "uri": resource_uri(artifact.artifact_id),
            "mimeType": MIME_TYPE,
            "text": spec.html,
        }
        meta = spec.ui_meta()
        if meta:
            content["_meta"] = {"ui": meta}
        return {"contents": [content]}

    def list_tools(self, created: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """MCP ``Tool`` objects for created tools (``name``, ``description``,
        ``inputSchema``); those that produced a live app carry the UI linkage. A tool
        the agent can see is ``visibility`` ``["model", "app"]``."""
        apps = {a.artifact_id for a in self._apps()}
        out = []
        for row in created:
            tool: dict[str, Any] = {
                "name": row["name"],
                "description": row.get("description", ""),
                "inputSchema": row.get("inputSchema") or {"type": "object"},
            }
            if row["name"] in apps:
                tool["_meta"] = tool_meta(row["name"])
            out.append(tool)
        return out


__all__ = [
    "CSP_FIELDS",
    "DEFAULT_CSP",
    "EXTENSION_ID",
    "KIND",
    "MIME_TYPE",
    "McpAppError",
    "McpAppSpec",
    "McpAppsEndpoint",
    "PROTOCOL_VERSION",
    "SANDBOX",
    "SERVER_ID",
    "URI_PREFIX",
    "artifact_id_of",
    "client_supports",
    "csp_header",
    "parse_source",
    "permission_policy",
    "resource_uri",
    "server_extensions",
    "spec_of",
    "tool_meta",
]
