# Vendored standards fixtures (test inputs only)

Fetched 2026-11-14 from the default branches of the projects' public repositories.
Nothing here is shipped; production code does not import these files.

| Directory | Upstream | Version / status | License |
| --- | --- | --- | --- |
| `a2ui_v1_0/` | github.com/google/A2UI (now a2ui-project/a2ui), `specification/v1_0/json/*`, `catalogs/basic/v1/catalog.json`, `specification/v1_0/test/cases/*` | A2UI v1.0, `specification/versions.json` marks it "current" (spec page: a2ui.org/specification/v1.0-a2ui/) | Apache-2.0 (`a2ui_v1_0/LICENSE`) |
| `mcp_apps/schema.json` | github.com/modelcontextprotocol/ext-apps, `src/generated/schema.json` | `@modelcontextprotocol/ext-apps` 2.1.0, spec `specification/2026-01-26/apps.mdx` (SEP-1865, Stable) | Apache-2.0 for new code (`mcp_apps/LICENSE`) |

`a2ui_v1_0/cases/` are the project's own conformance cases (they are run by the project with ajv);
`test_a2ui_v1.py` replays them with python-jsonschema to prove this harness reaches the same
verdicts as the official one before it judges our output.
