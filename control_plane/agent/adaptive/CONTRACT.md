# Adaptive agent: event contract v0

For the frontend. Everything the adaptive add-on (`agent_runtime: deep_agent` with `adaptive: {enabled: true}`) sends to
a client is a stream event on the same session stream every runtime uses (SSE from the
workflow stream endpoints, same bus as `content_delta`). Existing events are unchanged:
`content_delta`, `reasoning_start/_delta`, `tool_call`, `tool_result`, `html_card` (field
`content`), `chart_data`, `table_data`, ... An unknown `event_type` must be ignored, so v0 is
additive.

Every event below carries `event_type`, `timestamp` (ms), `session_id`, `run_id`.

## Outbound (server to client)

### `adaptive_tool` (live, right after the `tool_result` of every `tool` meta-tool call)

```json
{"event_type": "adaptive_tool", "session_id": "...", "run_id": "...", "timestamp": 1760000000000,
 "op": "create",
 "tool": {"name": "dose_calc", "version": 1, "status": "active",
          "description": "Weight-based dose", "capabilities": ["ui.html"]},
 "outcome": "ok",
 "reason": null}
```

- `op`: `create | read | list | update | delete | test | rollback`.
- `outcome`: `ok` or `rejected`. `rejected` means the gate or the request refused it; nothing
  the agent can use changed. `reason` is then a short code/message (`gate: static`,
  `already_exists`, `no_tests`, ...); it is `null` when `ok`.
- `tool` is `null` for `list` and for a request that named no valid tool. `status` is the
  version lifecycle state: `draft | tested | active | rejected | deprecated | deleted`.
  On a rejected create/update, `status` is `rejected` and `version` the attempted number.
- Use it to show "creating tool X ... ready" / "update rejected: why" chips. It is progress,
  not content.

### `adaptive_catalog` (once per run, just before the run ends)

```json
{"event_type": "adaptive_catalog", "session_id": "...", "run_id": "...", "timestamp": 0,
 "tools": [{"name": "dose_calc", "description": "Weight-based dose", "version": 2, "status": "active"}]}
```

The tools the agent has now (created ones only; ClientB starts with none). Replace your local
catalog with it. Always sent, `tools: []` when there are none.

### `ui_artifact_closed` (live, when a created tool closes a card)

```json
{"event_type": "ui_artifact_closed", "session_id": "...", "run_id": "...", "timestamp": 0,
 "artifact_id": "dose_calc"}
```
Remove the card with that `artifact_id`. Emitted when a tool returns `ui_artifact: {close: id}`.

### `ui_artifact` (live, when a created tool returns UI)

There is no built-in operation that shows UI: the agent creates a tool whose result
`extra_kwargs.ui_artifact` is `{artifact_id?, kind, source}`, `{artifact_id, patches}`,
`{mutates: id, ...}` or `{close: id}` (the output contract). The event below is what the
harness emits after checking it.

```json
{"event_type": "ui_artifact", "session_id": "...", "run_id": "...", "timestamp": 0,
 "artifact_id": "dose_calc", "kind": "html", "source": "<div style=\"color:var(--text)\">...</div>",
 "tokens_used": ["text", "surface"], "version": 2, "mutates": true}
```

- `artifact_id`: stable per producing tool. A card with the same `artifact_id` replaces the
  previous one in place.
- `kind`: `html`, `react` (render in a sandboxed iframe), `declarative` or `mcp_app` (see below).
- `source`: the card markup (same string as `html_card.content`). Markup only uses
  `var(--token)` from the supplied design system, no scripts, no external URLs.
- `tokens_used`: sorted design-token names referenced (without `--`).
- `version`: producing tool version. `mutates`: `true` when this replaces an earlier render
  of the same artifact (an earlier version of the tool had served, or it rendered before in this
  run). A tool whose first attempts were rejected is not a mutation: `version` can be 2 with
  `mutates: false`.
- For compatibility the existing post-run `html_card` event is still emitted for the same
  card. A client that handles `ui_artifact` should ignore the `html_card` of the same run
  when it already rendered that run's artifact (dedupe by `run_id`).

#### `kind: "declarative"` (catalog surfaces)

`source` is the canonical surface as JSON text (parse it), `tokens_used` is `[]`. Parsed:

```json
{"catalog": "acme-v1",
 "components": [
   {"id": "root", "component": "Card", "props": {"title": "Orders"}, "slots": {"children": ["total", "more"]}, "actions": {}},
   {"id": "total", "component": "Stat", "props": {"label": "Total", "value": {"path": "/total"}}, "slots": {}, "actions": {}},
   {"id": "more", "component": "Button", "props": {"label": "More"}, "slots": {},
    "actions": {"onPress": {"action": "more", "context": {"region": {"path": "/region"}}}}}],
 "data": {"region": "west", "total": 42},
 "actions": {"more": {"kind": "message", "text": "Show {region} detail"}}}
```

- `components` is flat: `id`, `component` (from YOUR catalog), `props`, `slots` (`{slot: [ids]}`;
  `children` is the default slot), `actions` (`{event: {action, context}}`); exactly one `root`.
  `data` is the model props bind to with `{"path": "/json/pointer"}`; `actions` are the named actions
  (`{kind: "message", text}` or `{kind: "tool", tool, args}`), host-side: you never execute them.
- Replace the rendered surface by `artifact_id` on each event (the full surface is sent every time;
  `mutates` says it evolves the previous one). Render only catalog components; render nothing else.
- With `session_metadata.adaptive_wire.surfaces = "a2ui"` the event also carries `a2ui`: a list of
  A2UI **v1.0** messages (a first version is ONE `createSurface` that carries `components` and
  `dataModel`; later versions `updateComponents` with the changed components and `updateDataModel`;
  a version that removes a component is `deleteSurface` + `createSurface`; bindings are `{"@path"}`).
  Verified against the official JSON schemas, the Python and TypeScript reference cores and the
  React renderer (DESIGN.md V1-V4); what does not map is listed there.

#### `kind: "mcp_app"` (MCP Apps view)

`source` is canonical JSON text (parse it): `{"html": "<!DOCTYPE html>...", "csp"?: {connectDomains,
resourceDomains, frameDomains, baseUriDomains}, "permissions"?: {camera|microphone|geolocation|
clipboardWrite: {}}, "prefersBorder"?: bool, "tools"?: [created read-only tool names the view may call],
"description"?}`. It is a sandboxed-iframe view: render it ONLY as the MCP Apps spec says (a `ui://`
resource, sandbox proxy on another origin with `allow-scripts allow-same-origin`, the CSP from
`mcp_apps.csp_header`, JSON-RPC over `postMessage`). The host-neutral server half is
`ui/mcp_apps.py` (resources, tool linkage, CSP) and `ui/mcp_apps_bridge.py` (the bridge), see DESIGN.md
V5-V8. The resource URI is `ui://adaptive/<artifact_id>`.

### `agui` (only when `adaptive_wire.format` is `"ag-ui"`)

`{"event_type": "agui", "timestamp": 0, "agui": {"type": "TEXT_MESSAGE_CONTENT", ...}}`: the AG-UI
event for the native event just before it; unwrap `agui` for an AG-UI client (the HTTP layer sends the
unwrapped event as one SSE `data:` line). Checked against the Python SDK models and the official
TypeScript client (DESIGN.md V9-V12). Mapping:

- run: `RUN_STARTED{threadId, runId}`, then `RUN_FINISHED{threadId, runId, outcome:{type:"success"}}` or
  `RUN_ERROR{message}`; text: `TEXT_MESSAGE_START/CONTENT/END`; reasoning: `REASONING_START`,
  `REASONING_MESSAGE_START/CONTENT/END`, `REASONING_END`; tools: `TOOL_CALL_START/ARGS/END` and
  `TOOL_CALL_RESULT`.
- State (our catalog and artifacts are STATE, not events): `STATE_DELTA` (JSON Patch) on
  `/adaptive/tools/<name>` and `/adaptive/artifacts/<artifact_id>` (value: the `ui_artifact` body without
  `a2ui`; `/adaptive/tools` is replaced by each `adaptive_catalog`). The first state event of a run
  creates `/adaptive` (`add`), so the client's other state keys are untouched; the run starts from
  a `STATE_SNAPSHOT` only when the host gives the encoder the client's own state.
- Activities: `ACTIVITY_SNAPSHOT` `activityType: "a2ui-surface"`, `content: {a2ui_operations: [...]}`
  (every operation since the surface was last created, so a fresh renderer replays it), and
  `activityType: "mcp-apps"`, `content: {resourceUri, serverId, serverHash, toolInput, result}`; both the
  conventions of the AG-UI `a2ui-middleware` / `mcp-apps-middleware`. `messageId` is
  `a2ui-surface-<id>` / `mcp-apps-<id>`; `replace: true`.
- Approvals: an `adaptive_approval_request` ends the run with `STATE_SNAPSHOT`, `MESSAGES_SNAPSHOT`,
  then `RUN_FINISHED{outcome:{type:"interrupt", interrupts:[{id: approval_id, reason:
  "adaptive:tool_approval", message, responseSchema: {approved: boolean}, expiresAt, metadata}]}}`; the
  client resumes with a new run whose `RunAgentInput.resume = [{interruptId, status, payload:
  {approved}}]` (`wire_agui.resume_decisions` reads it). Not wired to the approval store: phase 1
  requests no approvals.
- Not emitted: `adaptive_tool` rejections (the refusal is in the tool result), `STEP_*`,
  `ACTIVITY_DELTA`, token-level tool-argument streaming.

### `adaptive_approval_request` (phase 2 placeholder: NOT emitted yet)

```json
{"event_type": "adaptive_approval_request", "session_id": "...", "run_id": "...", "timestamp": 0,
 "approval_id": "...", "tool": {"name": "...", "version": 1, "hash": "..."},
 "capabilities": ["io.mediated"], "summary": "...", "expires_at": 0}
```

Phase 1 refuses risky capabilities, so nothing sends it. Render nothing for it today; the
reply path (`adaptive_approval_decision`) is specified with phase 2.

## Inbound (client to server)

`session_metadata.design_system` on the chat request (same place as other session metadata):

```json
{"name": "acme-ds",
 "tokens": {"text": "#111", "surface": "#fff", "radius-md": "8px"},
 "components": [{"name": "Card", "props": ["title", "tone"]}, {"name": "Stat", "props": ["label", "value"]}],
 "rules": ["Cards have a title row", "Numbers use tabular figures"]}
```

- `tokens`: name (with or without leading `--`) to value. Cards may only use these as
  `var(--name)`; raw color literals are refused by the gate.
- `components`: names, or `{name, props}`. Strings are accepted (`["Card"]`).
- `rules`: free-text design rules, shown to the agent.
- `catalog` (optional): the trusted components for declarative surfaces:
  `{"id": "acme-v1", "components": [{"name": "Stat", "props": {"label": {"type": "string",
  "required": true}, "tone": {"enum": ["good", "bad"]}, "value": {"type": "number"}},
  "slots": ["children"] or [{"name": "left", "max": 1, "accepts": ["Card"]}],
  "events": ["onPress"]}]}`. Prop types: string, number, integer, boolean, array, object, any;
  also `maxLength`, `minimum`, `maximum`. Its component names also join `components`.
- `ui_modes` (optional): any of `"declarative"`, `"html"`, `"react"`, `"mcp_app"`; the modes the agent may use
  (default `declarative` + `html`; declarative needs a catalog; react and mcp_app only when listed).
- Malformed input degrades to "no design system" (never an error).
- It reaches the agent context (`AgentContext.session_metadata`) and the system prompt.

### `ui_action` (a surface's named action fired)

```json
{"event_type": "ui_action", "surface_id": "orders", "action": "more", "source_component_id": "more",
 "context": {"region": "west"}}
```

`surface_id` is the `artifact_id`; `context` holds scalar values (the action's `context` bindings,
resolved by the client; at most 20 keys, strings cut at 500). The host derives tenant and user from
the session, never from this event; an event carrying identity or approval fields (`user_id`,
`tenant_id`, `approval_id`, `approved`, `decision`, ...) is refused. The result is a user message
(the action's text) or a call of a read-only created tool, through the usual checks; a generated
surface can never approve anything. A2UI's client `action` message maps to this (`name` to `action`,
`surfaceId` to `surface_id`, `sourceComponentId`, `context`).

### Stream selection (`session_metadata.adaptive_wire`)

`{"format": "ag-ui", "surfaces": "a2ui"}`, both optional, default native only.

## Compatibility and ordering

- Per run: `adaptive_tool` events interleave with `tool_call`/`tool_result`; `ui_artifact`
  arrives right after the tool result that produced it; `adaptive_catalog` is the last
  adaptive event; post-run cards (`html_card`) follow as before.
- Versioning: this is `v0`. Fields may be added; none will change meaning. Breaking changes
  bump the name (`adaptive_tool_v1`) and are announced here.
