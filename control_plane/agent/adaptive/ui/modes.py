"""Which UI modes a session may use, and the guide that teaches the choice.

Modes: ``declarative`` (pick components from the client's catalog; nothing
runs), ``html`` (a static card from design tokens), ``react`` (open-ended code
in the client's sandboxed iframe). The client allows a subset (``ui_modes`` in
its design-system metadata; the deployment default is declarative + html).
Declarative needs a catalog, so without one it is not offered.

Decision rule (also taught in the prompt, enforced here by refusing a mode that
is not allowed):

1. Use declarative when it is allowed and the catalog has the components the
   need calls for. It is the safest mode and the one that always matches the
   client's own look.
2. Otherwise html, for a static display the catalog cannot express.
3. Otherwise react, when it is allowed. React supersedes html: a client that
   allows react is not offered html (``effective_modes``).
4. If no allowed mode fits, answer in text and say what is missing.
"""

from __future__ import annotations

from typing import Optional, Sequence

from control_plane.agent.adaptive.design import DEFAULT_UI_MODES, DesignSystem

DECLARATIVE_GUIDE = """\
### Declarative surfaces (kind "declarative")
Show UI by choosing components from the catalog above; nothing you send is
code. There is no built-in "show" operation: create a tool with
`capabilities: ["ui.declarative"]` whose run returns
`{"context": "<short text>", "extra_kwargs": {"ui_artifact": {"kind": "declarative",
"source": {...}}}}`. The surface keeps the tool's name as its id: calling the tool
again with new arguments replaces it in place. `source` is an object:
`{"root": {"component": "Card", "props": {...}, "children": [ ...nested... ]},
"data": {...}, "actions": {...}}`. Every `component` and every prop must be in
the catalog (an unknown one is refused and the refusal lists what exists).
- Give an `id` to any component you may change later. The stored surface is a
  flat list of `{id, component, props, slots, actions}` (ids are filled in).
- Data: put values in `data` and bind a prop to them with `{"path": "/orders/0/name"}`
  (JSON pointer). A prop may be a literal or a binding. To show a result, the
  tool puts it in `data` itself; to show the latest result of another created
  tool or of itself, use the operation `{"op":"bind_result","path":"/orders",
  "tool":"<name>","pointer":"/rows"}` in `patches`.
- Actions: declare named actions in `actions` and attach them to an event the
  catalog lists for that component: `"actions": {"onPress": {"action": "more",
  "context": {"region": {"path": "/region"}}}}`. An action is
  `{"kind":"message","text":"Show {region} detail"}` (it becomes the user's next
  message) or `{"kind":"tool","tool":"<read-only tool>","args":{"region":"{region}"}}`.
  An action can never approve anything or reach a tool that writes.
- Change a surface in place by returning `{"ui_artifact": {"patches": [ops]}}`
  instead of `source`: `set_props` `{id, props}` (null removes a prop), `add`
  `{parent, slot?, index?, node}`, `remove` `{id}`, `replace` `{id, node}`,
  `set_data` `{path, value}`, `bind_result`, `set_actions` `{actions}`. The
  surface keeps its id and gets the next version.
- No markup, urls, scripts or handlers anywhere; plain text only."""


MCP_APP_GUIDE = """\
### MCP App views (kind "mcp_app")
For an interactive view the catalog cannot express, when the client allows it. Create a
tool with `capabilities: ["ui.mcp_app"]` returning `{"context": "<short text>",
"extra_kwargs": {"ui_artifact": {"kind": "mcp_app", "source": "<!DOCTYPE html>..."}}}`.
It is served as an MCP Apps `ui://` resource into a sandboxed iframe with a closed CSP:
a complete HTML5 document (doctype, html, head, body), inline script and style only,
no external URLs, no network APIs, no <base>/<object>/<embed>/<form action>, no eval,
no window.open, no top/parent access except `window.parent.postMessage`. `source` may
instead be `{"html": "...", "tools": ["<read-only tool>"], "prefersBorder": true}`:
`tools` are the created read-only tools the view may call over the bridge
(`tools/call`); `csp.*Domains` and `permissions` are refused unless the host approved
them (assume none). The view talks to the host only through the JSON-RPC bridge
(`ui/initialize`, `tools/call`, `ui/message`)."""


def effective_modes(
    design: Optional[DesignSystem],
    default: Sequence[str] = DEFAULT_UI_MODES,
) -> tuple[str, ...]:
    """The modes this session may use: the client's ``ui_modes`` (else
    ``default``), minus declarative when there is no catalog."""
    chosen = (
        design.ui_modes
        if design is not None and design.ui_modes is not None
        else tuple(default)
    )
    has_catalog = design is not None and design.has_catalog
    allowed = tuple(m for m in chosen if m != "declarative" or has_catalog)
    if "react" in allowed and design is not None and design.ui_modes is not None:
        # A client that names react in its own ``ui_modes`` chose rich surfaces: react is a
        # superset of html (static markup is a component with no state), so html is not
        # offered and a draft of kind html is refused with the allowed modes. (The
        # deployment default is left as configured.)
        allowed = tuple(m for m in allowed if m != "html")
    return allowed


def refusal(kind: str, modes: Sequence[str], design: Optional[DesignSystem]) -> str:
    """Why ``kind`` is refused here, with what to do."""
    if kind == "declarative" and "declarative" not in modes:
        if design is None or not design.has_catalog:
            return (
                "declarative surfaces are not available: the client supplied no "
                f"component catalog (allowed here: {list(modes) or 'none'})"
            )
    return f"this client does not allow {kind!r} UI (allowed here: {list(modes) or 'none'})"


def mode_block(design: Optional[DesignSystem], modes: Sequence[str]) -> str:
    """The prompt block: what is allowed, the decision rule, the declarative guide."""
    if not modes:
        return (
            "UI: this client allows no generated UI. Answer in text and say what "
            "a visual would have shown."
        )
    lines = [f"UI modes allowed for this client: {', '.join(modes)}. Use no other."]
    order = [m for m in ("declarative", "html", "react", "mcp_app") if m in modes]
    rule = []
    if "declarative" in modes:
        rule.append(
            "prefer declarative whenever the catalog has the components the need "
            "calls for"
        )
    if "html" in modes:
        rule.append(
            "html"
            + (" otherwise" if rule else "")
            + " for a static display the catalog cannot express"
        )
    if "mcp_app" in modes:
        rule.append("mcp_app for an interactive view only when nothing above fits")
    if "react" in modes:
        rule.append(
            "react for every other UI: dashboards, rankings, comparisons, "
            "simulators and apps, built from the design-system components"
            if rule
            else "react for UI"
        )
    rule.append("if none fits, answer in text and say what is missing")
    lines.append(
        "Choose in this order (" + " > ".join(order) + "): " + "; ".join(rule) + "."
    )
    if "declarative" in modes:
        lines.append(DECLARATIVE_GUIDE)
    if "mcp_app" in modes:
        lines.append(MCP_APP_GUIDE)
    return "\n".join(lines)


__all__ = [
    "DECLARATIVE_GUIDE",
    "MCP_APP_GUIDE",
    "effective_modes",
    "mode_block",
    "refusal",
]
