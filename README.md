# harness-core

The agent harness and adaptive-learning core extracted from a larger assistant backend:

- `control_plane/agent/` — the agent kernel and runtimes, session and context handling, tool registry and runner, narration/streaming, speculation.
- `control_plane/agent/adaptive/` — the adaptive layer: tool store and catalog, trust and approval gate, learning loop (curator, learner, skills, replay), UI adaptation, red-team and conformance suites.
- `control_plane/sdk/` — the small contract a client plugs into.
- `control_plane/connectors/llm`, `control_plane/connectors/sandbox` — model and sandbox adapters.
- `control_plane/events/` — the event bus.
- `tests/unit/control_plane/` — the matching unit tests.

This is a source drop, not a runnable package: it imports sibling modules (config, tenancy, database, prompts) that are not included. Company and client names have been removed or replaced with neutral ones.
