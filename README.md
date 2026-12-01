# harness-core

An agent harness with an adaptive learning layer, extracted from a larger assistant backend.

## What is here
- `control_plane/agent/` the agent kernel and runtimes (deep agent, LangGraph), session and context handling, tool registry and runner, narration, streaming, speculation.
- `control_plane/agent/adaptive/` the adaptive layer: tool store and catalog, trust and approval gate, the learning loop (curator, learner, skills, replay), UI adaptation, red-team and conformance suites.
- `control_plane/sdk/` the contract a client plugs into. Client packs themselves are not included.
- `control_plane/connectors/` LLM, sandbox, storage, search, alerts, identity, notifications and voice adapters, plus the CRM interface (vendor implementations removed).
- `control_plane/{config,tenancy,auth,database,events,prompts,api,entrypoints}` the supporting modules the harness imports.
- `control_plane/features/` the conversation, call-logging, voice, notification, analytics and admin services that drive the agent.
- `libs/` shared libraries the above depend on (logging, sandbox isolation, data models, database repositories, caching, search, feature flags, ACLs, email, workflow helpers).
- `tests/unit/control_plane/` the unit tests for the agent and SDK.

## Left out on purpose
Client packs and per-client prompts and tools, vendor integrations, seed data, migrations, and deployment files. A few imports still point at those, so this is a source drop to read and adapt, not a runnable package. Company and client names have been replaced with neutral ones.
