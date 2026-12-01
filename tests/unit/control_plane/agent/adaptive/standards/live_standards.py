"""Live runs, one per standard, through the REAL adaptive runtime and a real model.

Dev script (not a test). From src/, with the LLM env:
  /path/to/workspace/harness-next/scripts/with-llm-env.sh \
    uv run python ../tests/unit/control_plane/agent/adaptive/standards/live_standards.py MODE [N]
MODE is ``a2ui`` (declarative surfaces as A2UI v1.0, every message checked against the
official schema and the official reference processor), ``agui`` (the runtime's AG-UI
stream replayed to the official TypeScript client) or ``mcp`` (an MCP App resource read
by the official SDK client, handshaken by the official View runtime and loaded in jsdom).
Requests and follow-ups are written by the model per run (no fixed bank).
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import a2ui_schema as official  # noqa: E402
import test_agui as agui_support  # noqa: E402
from a2ui.core.catalog import Catalog as OfficialCatalog  # noqa: E402
from a2ui.core.processing import MessageProcessor  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
)
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from node_support import run_node  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from test_adaptive_runtime import Prompt, make_context  # noqa: E402

from control_plane.agent.adaptive.design import DesignSystem  # noqa: E402
from control_plane.agent.adaptive.executor import SandboxToolExecutor  # noqa: E402
from control_plane.agent.adaptive.services import AdaptiveServices  # noqa: E402
from control_plane.agent.adaptive.store import MemoryToolStore  # noqa: E402
from control_plane.agent.adaptive.system import DenyAllApprover  # noqa: E402
from control_plane.agent.adaptive.testing import (  # noqa: E402
    FakeClock,
    FakeSandbox,
    SequentialIds,
)
from control_plane.agent.adaptive.ui import mcp_apps as mcp  # noqa: E402
from control_plane.agent.adaptive.ui.a2ui_catalog import (
    catalog_definition,  # noqa: E402
)
from control_plane.agent.runtime.base import RunFinished  # noqa: E402
from control_plane.sdk.testing import (
    ScriptedAdaptiveRuntime as AdaptiveAgent,  # noqa: E402
)

MODE = sys.argv[1] if len(sys.argv) > 1 else "a2ui"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = Path(os.environ.get("LIVE_OUT", f"/tmp/adaptive-standards-live-{MODE}"))
MODEL = os.environ["HARNESS_MAIN_MODEL"]
PRICE = (2.00, 10.00, 0.10)  # in, out, cached in, per 1M tokens (list)
client = AsyncOpenAI(
    base_url=os.environ["AZURE_OPENAI_BASE_URL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    timeout=180,
)
usage = {"in": 0, "out": 0, "cached": 0, "calls": 0}

CATALOG = {
    "id": "field-ui-v1",
    "components": [
        {
            "name": "Card",
            "props": {"title": {"type": "string", "maxLength": 80}},
            "slots": ["children"],
        },
        {
            "name": "Stack",
            "props": {"gap": {"enum": ["sm", "md", "lg"]}},
            "slots": ["children"],
        },
        {"name": "Row", "slots": ["children"]},
        {
            "name": "Stat",
            "props": {
                "label": {"type": "string", "required": True},
                "value": {"type": "any", "required": True},
                "unit": {"type": "string"},
                "tone": {"enum": ["neutral", "good", "warn", "bad"]},
            },
        },
        {
            "name": "Badge",
            "props": {
                "text": {"type": "string", "required": True},
                "tone": {"enum": ["neutral", "accent"]},
            },
        },
        {
            "name": "Text",
            "props": {
                "text": {"type": "string", "required": True},
                "muted": {"type": "boolean"},
            },
        },
        {
            "name": "Table",
            "props": {
                "columns": {"type": "array", "required": True},
                "rows": {"type": "array", "required": True},
            },
        },
        {
            "name": "Button",
            "props": {"label": {"type": "string", "required": True}},
            "events": ["onPress"],
        },
    ],
}
MODES = {
    "a2ui": ["declarative"],
    "agui": ["declarative", "html"],
    "mcp": ["mcp_app"],
}[MODE]
META = {
    "design_system": {
        "name": "field-ui",
        "tokens": {"text": "#1b2430", "surface": "#fff"},
        "ui_modes": MODES,
        **({"catalog": CATALOG} if MODE != "mcp" else {}),
    },
    "adaptive_wire": {"format": "ag-ui", "surfaces": "a2ui"},
}
DESIGN = DesignSystem.from_metadata(META)


class ResponsesModel:
    """The runtime's model port over the Azure Responses API."""

    def __init__(self):
        self.tools = []
        self.system = ""

    def build(self, prompt, tools):
        self.tools = [
            {"type": "function", **convert_to_openai_tool(t)["function"]} for t in tools
        ]
        return self

    def request_kwargs(self, cache_key):
        return {}

    def history(self, messages):
        return messages

    async def ainvoke(self, messages, config=None, **kwargs):
        items = []
        for m in messages:
            if isinstance(m, SystemMessage):
                items.append({"role": "system", "content": str(m.content)})
            elif isinstance(m, HumanMessage):
                items.append({"role": "user", "content": str(m.content)})
            elif isinstance(m, ToolMessage):
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m.tool_call_id,
                        "output": str(m.content),
                    }
                )
            elif isinstance(m, AIMessage):
                if m.content:
                    text = (
                        m.content
                        if isinstance(m.content, str)
                        else "".join(
                            p.get("text", "") for p in m.content if isinstance(p, dict)
                        )
                    )
                    if text:
                        items.append({"role": "assistant", "content": text})
                for c in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": c["id"],
                            "name": c["name"],
                            "arguments": json.dumps(c["args"]),
                        }
                    )
        r = await respond(items, self.tools)
        calls = [
            {"name": i.name, "args": json.loads(i.arguments or "{}"), "id": i.call_id}
            for i in r.output
            if i.type == "function_call"
        ]
        return AIMessage(content=r.output_text or "", tool_calls=calls)


async def respond(items, tools=None):
    for attempt in range(4):
        try:
            kwargs = {"model": MODEL, "input": items}
            if tools:
                kwargs["tools"] = tools
            r = await client.responses.create(**kwargs)
            break
        except Exception:
            if attempt == 3:
                raise
            await asyncio.sleep(2**attempt)
    u = r.usage
    usage["in"] += u.input_tokens
    usage["out"] += u.output_tokens
    usage["cached"] += getattr(u.input_tokens_details, "cached_tokens", 0) or 0
    usage["calls"] += 1
    return r


ASK = {
    "a2ui": "each asking to SEE a small visual summary (cards, stats, a table, a button to ask for more) of data the request itself includes (3-8 concrete data points in the text); the follow-up asks to change it (add, remove or re-emphasise something)",
    "agui": "each asking to SEE a small visual summary of data the request itself includes (3-8 concrete data points in the text); the follow-up asks to change it",
    "mcp": "each asking for a small INTERACTIVE self-contained widget (for example a calculator, a filterable list of items given in the request, a checklist, a unit converter, a timer) whose data the request includes; the follow-up asks to change its behaviour or layout",
}


async def gen_tasks(n):
    r = await respond(
        [
            {
                "role": "user",
                "content": f"Write {n} diverse, realistic chat requests that different professionals (sales rep, nurse, "
                f"analyst, logistics lead, teacher, finance) might send an assistant, {ASK[MODE]}. Reply JSON only: "
                '[{"request": "...", "followup": "..."}]',
            }
        ]
    )
    text = r.output_text
    return json.loads(text[text.index("[") : text.rindex("]") + 1])[:n]


async def one_run(i, task):
    clock, ids = FakeClock(), SequentialIds()
    services = AdaptiveServices(
        store=MemoryToolStore(clock),
        executor=SandboxToolExecutor(FakeSandbox(), clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
        ui_modes=tuple(MODES),
    )
    agent = AdaptiveAgent(services=services)
    stats = {"task": task, "turns": []}
    messages = []
    events = []
    t0 = time.time()
    for turn, text in enumerate((task["request"], task["followup"])):
        ctx = make_context(
            session_id=f"s{i}",
            run_id=f"r{i}-{turn}",
            user_id=f"u{i}",
            session_metadata=META,
        )
        ctx.thread_id = f"th{i}"
        ctx.messages = messages + [HumanMessage(text, id=f"h{i}-{turn}")]
        items = [x async for x in agent.run(ResponsesModel(), [], Prompt(), ctx)]
        finished = next(x for x in items if isinstance(x, RunFinished))
        messages = messages_from_dict(list(finished.messages))
        run_events = [x for x in items if isinstance(x, dict)]
        events.append(run_events)
        shown = [e for e in run_events if e.get("event_type") == "ui_artifact"]
        rounds = sum(1 for e in run_events if e.get("event_type") == "tool_call")
        refused = [
            e
            for e in run_events
            if e.get("event_type") == "adaptive_tool" and e.get("outcome") == "rejected"
        ]
        stats["turns"].append(
            {
                "artifacts": [
                    (e["artifact_id"], e["kind"], e["version"], bool(e.get("mutates")))
                    for e in shown
                ],
                "tool_rounds": rounds,
                "rejections": [e.get("reason") for e in refused],
            }
        )
    stats["seconds"] = round(time.time() - t0, 1)
    stats["live"] = [
        (a.artifact_id, a.kind, a.version) for a in services.book_for(ctx).live
    ]
    stats["events"] = events
    stats["book"] = services.book_for(ctx)
    return stats


def check_a2ui(stats):
    """Every A2UI message of both turns against the official schema and processor."""
    doc = catalog_definition(DESIGN.catalog)
    messages = [m for turn in stats["events"] for e in turn for m in e.get("a2ui", [])]
    if not messages:
        return {"messages": 0, "schema_ok": False, "reference_ok": False}
    problems = [
        f"{k}: {official.errors(m, catalog=doc)}"
        for k, m in enumerate(messages)
        if official.errors(m, catalog=doc)
    ]
    reference = True
    try:
        cat = OfficialCatalog.from_json({**doc, "$id": "https://example.test/c.json"})
        proc = MessageProcessor(catalogs=[cat])
        proc.process_messages(messages)
    except Exception as error:
        reference = False
        problems.append(f"reference: {str(error)[:200]}")
    ts = run_node(
        "a2ui_core.mjs",
        {
            "catalog": {**doc, "$id": "https://example.test/c.json"},
            "messages": messages,
        },
    )
    return {
        "messages": len(messages),
        "schema_ok": not [p for p in problems if not p.startswith("reference")],
        "reference_ok": reference,
        "ts_core_ok": ts["errors"] == [],
        "problems": problems[:3],
    }


def check_agui(stats):
    """Replay the runtime's AG-UI stream, per turn, to the official TS client."""
    turns = [
        [e["agui"] for e in turn if e.get("event_type") == "agui"]
        for turn in stats["events"]
    ]
    runs = [lambda body, k=k: turns[k] for k in range(len(turns))]
    server = agui_support.Endpoint(runs)
    try:
        out = run_node(
            "agui_client.mjs",
            {"url": server.url, "state": {}, "runs": [{} for _ in turns]},
        )["runs"]
    finally:
        server.close()
    last = out[-1]
    artifacts = (last["state"] or {}).get("adaptive", {}).get("artifacts", {})
    return {
        "events": [len(t) for t in turns],
        "client_errors": [r["error"] for r in out if r["error"]],
        "artifacts_in_client_state": sorted(artifacts),
        "activities": sorted(
            {m["activityType"] for m in last["messages"] if m["role"] == "activity"}
        ),
    }


async def check_mcp(stats):
    book = stats["book"]
    endpoint = mcp.McpAppsEndpoint(book)
    apps = [a for a in book.live if a.kind == "mcp_app"]
    result = {"apps": len(apps)}
    if not apps:
        return result
    ok = []
    for app in apps:
        read = endpoint.read_resource(mcp.resource_uri(app.artifact_id))["contents"][0]
        probe = run_node("html_probe.mjs", {"html": read["text"]})
        ok.append(
            {
                "mime": read["mimeType"] == mcp.MIME_TYPE,
                "html_chars": len(read["text"]),
                "script_errors": probe["errors"][:2],
                "text": probe["text"][:80],
                "posts": [m.get("method") for m in probe["messages"]][:4],
            }
        )
    result["resources"] = ok
    return result


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = await gen_tasks(N)
    results = await asyncio.gather(
        *[one_run(i, t) for i, t in enumerate(tasks)], return_exceptions=True
    )
    rows = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            rows.append({"i": i, "error": f"{type(r).__name__}: {str(r)[:200]}"})
            continue
        row = {
            "i": i,
            "turns": r["turns"],
            "live": r["live"],
            "seconds": r["seconds"],
        }
        try:
            if MODE == "a2ui":
                row["check"] = check_a2ui(r)
            elif MODE == "agui":
                row["check"] = check_agui(r)
            else:
                row["check"] = await check_mcp(r)
        except Exception as error:
            row["check"] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        rows.append(row)
    cost = (
        (usage["in"] - usage["cached"]) / 1e6 * PRICE[0]
        + usage["cached"] / 1e6 * PRICE[2]
        + usage["out"] / 1e6 * PRICE[1]
    )
    good = [r for r in rows if "turns" in r]
    summary = {
        "mode": MODE,
        "n": len(rows),
        "errors": [r["error"] for r in rows if "error" in r],
        "first_turn_artifact": sum(bool(r["turns"][0]["artifacts"]) for r in good),
        "followup_artifact": sum(bool(r["turns"][1]["artifacts"]) for r in good),
        "followup_in_place": sum(
            any(a[3] for a in r["turns"][1]["artifacts"]) for r in good
        ),
        "tool_rounds_first": [r["turns"][0]["tool_rounds"] for r in good],
        "tool_rounds_follow": [r["turns"][1]["tool_rounds"] for r in good],
        "rejections": sorted(
            {x for r in good for t in r["turns"] for x in t["rejections"] if x}
        ),
        "checks": [r.get("check") for r in good],
        "seconds": [r["seconds"] for r in good],
        "usage": usage,
        "cost_usd": round(cost, 3),
    }
    print(json.dumps(summary, indent=1, default=str))
    (OUT / "live_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1, default=str)
    )


asyncio.run(main())
