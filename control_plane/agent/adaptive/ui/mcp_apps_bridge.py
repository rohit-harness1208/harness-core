"""The View-to-host bridge of an MCP App (JSON-RPC 2.0 over ``postMessage``).

Host-neutral: the frontend (or any host) moves the messages; ``AppBridge.handle``
decides. It implements the host side of SEP-1865 ("Communication Protocol", "MCP Apps
Specific Messages", "Standard MCP Messages", "Host Capabilities"): ``ui/initialize`` ->
``ui/notifications/initialized`` first and nothing else before it; ``tools/call`` only
for tools the app declared (``tools``) and only through the host's own gated callable;
``resources/read`` only for the app's own resource; ``ui/message``,
``ui/update-model-context``, ``ui/open-link``, ``ui/request-display-mode``, ``ping``,
``notifications/message``, ``ui/notifications/size-changed``. Every other method is
``-32601``; ``ui/notifications/sandbox-*`` from a View is dropped (reserved for the
sandbox proxy).

What the View asks that changes the conversation is never done here: it comes back as
``effects`` the host applies under its own rules (a ``message`` becomes a USER turn the
host may put behind a confirmation; ``model_context`` is untrusted text for the model;
``open_link`` only when the host policy allows it, https only). A View is generated
code: it can never approve anything and holds no identity.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from control_plane.agent.adaptive.ui.mcp_apps import (
    MIME_TYPE,
    PROTOCOL_VERSION,
    McpAppError,
    McpAppsEndpoint,
    McpAppSpec,
    resource_uri,
)
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy

INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
SERVER_ERROR = -32000
RESOURCE_NOT_FOUND = -32002

ToolCaller = Callable[[str, Mapping[str, Any]], Awaitable[Mapping[str, Any]]]


@dataclasses.dataclass(frozen=True)
class Effect:
    """Something the View asked the host to do. ``kind``: ``message`` | ``model_context``
    | ``open_link`` | ``log`` | ``size`` | ``display_mode``."""

    kind: str
    data: Mapping[str, Any]


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _result(request_id: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": dict(result)}


class AppBridge:
    def __init__(
        self,
        artifact_id: str,
        spec: McpAppSpec,
        policy: Optional[McpAppPolicy] = None,
        *,
        endpoint: Optional[McpAppsEndpoint] = None,
        call_tool: Optional[ToolCaller] = None,
        tool: Optional[Mapping[str, Any]] = None,
        host_name: str = "adaptive-host",
        host_version: str = "1.0.0",
        theme: str = "light",
    ) -> None:
        self.artifact_id = artifact_id
        self.spec = spec
        self.policy = policy or McpAppPolicy()
        self.endpoint = endpoint
        self.call_tool = call_tool
        self.tool = tool
        self.host_info = {"name": host_name, "version": host_version}
        self.theme = theme
        self.effects: list[Effect] = []
        self.initialized = False
        self.ready = False
        self._messages = 0
        self.display_mode = "inline"
        #: ``appCapabilities.availableDisplayModes`` from ``ui/initialize`` (None: not sent)
        self.app_display_modes: Optional[list[str]] = None
        self._input_sent = False

    # ---------------------------------------------------------- host -> view

    def host_capabilities(self) -> dict[str, Any]:
        caps: dict[str, Any] = {"logging": {}}
        if self.policy.allow_open_links:
            caps["openLinks"] = {}
        if self.spec.tools and self.call_tool is not None:
            caps["serverTools"] = {}
        if self.endpoint is not None:
            caps["serverResources"] = {}
        sandbox: dict[str, Any] = {}
        if self.policy.allowed_permissions:
            granted = [
                p for p in self.spec.permissions if p in self.policy.allowed_permissions
            ]
            sandbox["permissions"] = {p: {} for p in granted}
        if self.spec.csp:
            sandbox["csp"] = {k: list(v) for k, v in self.spec.csp.items() if v}
        if sandbox:
            caps["sandbox"] = sandbox
        return caps

    def host_context(self) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "theme": self.theme,
            "displayMode": self.display_mode,
            "availableDisplayModes": list(self.policy.display_modes),
            "platform": "web",
        }
        if self.tool is not None:
            ctx["toolInfo"] = {"tool": dict(self.tool)}
        return ctx

    def _require_ready(self) -> None:
        if not self.ready:
            raise RuntimeError(
                "the View has not sent ui/notifications/initialized yet: the host MUST "
                "NOT send it anything before"
            )

    def host_context_changed(self, **changes: Any) -> dict[str, Any]:
        """``ui/notifications/host-context-changed`` (partial ``HostContext``)."""
        self._require_ready()
        return {
            "jsonrpc": "2.0",
            "method": "ui/notifications/host-context-changed",
            "params": dict(changes),
        }

    def tool_input_partial(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """``ui/notifications/tool-input-partial``: best-effort arguments while the model
        is still streaming them. The host MUST stop once ``tool_input`` was sent."""
        self._require_ready()
        if self._input_sent:
            raise RuntimeError(
                "the host MUST stop sending tool-input-partial once tool-input was sent"
            )
        return {
            "jsonrpc": "2.0",
            "method": "ui/notifications/tool-input-partial",
            "params": {"arguments": dict(arguments)},
        }

    def tool_input(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self._require_ready()
        self._input_sent = True
        return {
            "jsonrpc": "2.0",
            "method": "ui/notifications/tool-input",
            "params": {"arguments": dict(arguments)},
        }

    def tool_result(self, result: Mapping[str, Any]) -> dict[str, Any]:
        self._require_ready()
        return {
            "jsonrpc": "2.0",
            "method": "ui/notifications/tool-result",
            "params": dict(result),
        }

    def tool_cancelled(self, reason: str) -> dict[str, Any]:
        self._require_ready()
        return {
            "jsonrpc": "2.0",
            "method": "ui/notifications/tool-cancelled",
            "params": {"reason": reason},
        }

    def teardown(self, request_id: Any, reason: Optional[str] = None) -> dict[str, Any]:
        """``ui/resource-teardown``. The spec text says ``params: {reason}``; the official
        JSON schema (and so the SDK) says ``params: {}`` with no extra keys: ``reason`` is
        sent only when given."""
        self._require_ready()
        params = {"reason": reason} if reason else {}
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "ui/resource-teardown",
            "params": params,
        }

    # ---------------------------------------------------------- view -> host

    async def handle(self, message: Any) -> Optional[dict[str, Any]]:
        """The response to a View message (None for notifications)."""
        if not isinstance(message, Mapping) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        try:
            size = len(json.dumps(message))
        except (TypeError, ValueError):
            return _error(message.get("id"), INVALID_REQUEST, "message is not JSON")
        method, request_id = message.get("method"), message.get("id")
        if size > self.policy.max_message_bytes:
            return _error(request_id, INVALID_REQUEST, "message too large")
        if not isinstance(method, str):
            return (
                None
                if "id" not in message
                else _error(request_id, INVALID_REQUEST, "no method")
            )
        params = message.get("params")
        params = params if isinstance(params, Mapping) else {}
        is_request = "id" in message
        if method.startswith("ui/notifications/sandbox-"):
            return None  # reserved for the sandbox proxy; a View may not send it
        if method == "ui/initialize":
            return self._initialize(request_id, params)
        if method == "ui/notifications/initialized":
            if self.initialized:
                self.ready = True
            return None
        if not self.ready:
            return (
                _error(
                    request_id,
                    INVALID_REQUEST,
                    "send ui/initialize and then initialized first",
                )
                if is_request
                else None
            )
        handler = _HANDLERS.get(method)
        if handler is None:
            return (
                _error(request_id, METHOD_NOT_FOUND, f"method not supported: {method}")
                if is_request
                else None
            )
        response = await handler(self, request_id, params)
        return response if is_request else None

    # ------------------------------------------------------------- handlers

    def _initialize(self, request_id: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        self.initialized = True
        caps = params.get("appCapabilities")
        modes = caps.get("availableDisplayModes") if isinstance(caps, Mapping) else None
        if isinstance(modes, list) and all(isinstance(m, str) for m in modes):
            self.app_display_modes = list(modes)
        return _result(
            request_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "hostInfo": self.host_info,
                "hostCapabilities": self.host_capabilities(),
                "hostContext": self.host_context(),
            },
        )

    async def _ping(self, request_id: Any, params: Mapping[str, Any]) -> dict[str, Any]:
        return _result(request_id, {})

    async def _tools_call(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, Mapping):
            return _error(
                request_id, INVALID_PARAMS, "tools/call needs name and arguments"
            )
        if name not in self.spec.tools or self.call_tool is None:
            return _error(
                request_id,
                SERVER_ERROR,
                f"tool {name!r} is not callable by this app (declared: {list(self.spec.tools) or 'none'})",
            )
        try:
            result = await self.call_tool(name, dict(args))
        except PermissionError as refusal:
            return _error(request_id, SERVER_ERROR, str(refusal) or "tool call refused")
        return _result(request_id, result)

    async def _resources_read(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        uri = params.get("uri")
        if self.endpoint is None or uri != resource_uri(self.artifact_id):
            return _error(
                request_id, RESOURCE_NOT_FOUND, "an app may read only its own resource"
            )
        try:
            return _result(request_id, self.endpoint.read_resource(uri))
        except McpAppError:
            return _error(request_id, RESOURCE_NOT_FOUND, "resource not found")

    async def _message(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        # The spec text (2026-01-26) shows ``content`` as ONE block; the official JSON
        # schema and SDK send a LIST of blocks. Both are accepted.
        content = params.get("content")
        blocks = [content] if isinstance(content, Mapping) else content
        texts = []
        if isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)):
            for block in blocks:
                if (
                    isinstance(block, Mapping)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ):
                    texts.append(block["text"])
                else:
                    texts = []
                    break
        text = "\n".join(texts)
        if params.get("role") != "user" or not text.strip():
            return _error(
                request_id,
                INVALID_PARAMS,
                "ui/message needs role 'user' and text content",
            )
        if self._messages >= self.policy.max_messages:
            return _error(
                request_id, SERVER_ERROR, "message sending denied (limit reached)"
            )
        self._messages += 1
        self.effects.append(
            Effect("message", {"text": text[: self.policy.max_message_chars]})
        )
        return _result(request_id, {})

    async def _model_context(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        blocks = params.get("content") or []
        structured = params.get("structuredContent")
        if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
            return _error(
                request_id, INVALID_PARAMS, "content must be a list of content blocks"
            )
        texts = []
        for block in blocks:
            if not isinstance(block, Mapping) or block.get("type") != "text":
                return _error(
                    request_id, SERVER_ERROR, "only text content blocks are accepted"
                )
            texts.append(str(block.get("text", ""))[: self.policy.max_message_chars])
        if structured is not None and not isinstance(structured, Mapping):
            return _error(
                request_id, INVALID_PARAMS, "structuredContent must be an object"
            )
        self.effects.append(
            Effect(
                "model_context", {"text": "\n".join(texts), "structured": structured}
            )
        )
        return _result(request_id, {})

    async def _open_link(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        url = params.get("url")
        parts = urlsplit(url) if isinstance(url, str) else None
        if parts is None or parts.scheme != "https" or not parts.hostname:
            return _error(request_id, SERVER_ERROR, "Invalid URL")
        if not self.policy.allow_open_links:
            return _error(request_id, SERVER_ERROR, "Link opening denied by policy")
        self.effects.append(Effect("open_link", {"url": url}))
        return _result(request_id, {})

    async def _display_mode(
        self, request_id: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        # spec: never a mode the host does not offer, nor one the View did not declare
        # (when it declared any); the response is the resulting mode either way.
        mode = params.get("mode")
        if (
            isinstance(mode, str)
            and mode in self.policy.display_modes
            and (self.app_display_modes is None or mode in self.app_display_modes)
            and mode != self.display_mode
        ):
            self.display_mode = mode
            self.effects.append(Effect("display_mode", {"mode": mode}))
        return _result(request_id, {"mode": self.display_mode})

    async def _log(self, request_id: Any, params: Mapping[str, Any]) -> None:
        self.effects.append(
            Effect(
                "log",
                {
                    "level": str(params.get("level", "info")),
                    "data": str(params.get("data", ""))[:500],
                },
            )
        )

    async def _size(self, request_id: Any, params: Mapping[str, Any]) -> None:
        def clamp(value: Any) -> Optional[int]:
            return (
                max(0, min(int(value), 10_000))
                if isinstance(value, (int, float))
                else None
            )

        self.effects.append(
            Effect(
                "size",
                {
                    "width": clamp(params.get("width")),
                    "height": clamp(params.get("height")),
                },
            )
        )


_HANDLERS: dict[str, Callable[..., Awaitable[Any]]] = {
    "ping": AppBridge._ping,
    "tools/call": AppBridge._tools_call,
    "resources/read": AppBridge._resources_read,
    "ui/message": AppBridge._message,
    "ui/update-model-context": AppBridge._model_context,
    "ui/open-link": AppBridge._open_link,
    "ui/request-display-mode": AppBridge._display_mode,
    "notifications/message": AppBridge._log,
    "ui/notifications/size-changed": AppBridge._size,
}

__all__ = [
    "AppBridge",
    "Effect",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "MIME_TYPE",
    "RESOURCE_NOT_FOUND",
    "SERVER_ERROR",
]
