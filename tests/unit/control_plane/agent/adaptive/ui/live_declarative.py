"""Live run: the real model builds declarative surfaces from a catalog through tools it
creates (there is no built-in show op), then updates each in place.

Dev script (not a test). From src/, with the LLM env:
  /path/to/workspace/harness-next/scripts/with-llm-env.sh \
    uv run python ../tests/unit/control_plane/agent/adaptive/ui/live_declarative.py [N]
Requests and follow-ups are written by the model per run (no fixed bank).
"""

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

from openai import AsyncOpenAI

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.exposure import FORGE_DESCRIPTION, FORGE_SCHEMA
from control_plane.agent.adaptive.prompt import compose
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import FakeClock, FakeSandbox, SequentialIds
from control_plane.agent.adaptive.ui.modes import effective_modes

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = os.environ.get("LIVE_OUT", "/tmp/adaptive-declarative-live")
MODEL = os.environ["HARNESS_MAIN_MODEL"]
PRICE = (2.00, 10.00, 0.10)  # in, out, cached in, per 1M tokens (list)
client = AsyncOpenAI(
    base_url=os.environ["AZURE_OPENAI_BASE_URL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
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
DESIGN = DesignSystem.from_metadata(
    {
        "design_system": {
            "name": "field-ui",
            "tokens": {"text": "#1b2430", "surface": "#fff"},
            "catalog": CATALOG,
        }
    }
)
MODES = effective_modes(DESIGN)
SYSTEM = compose("You are a concise assistant for field professionals.", DESIGN, MODES)
FORGE = {
    "type": "function",
    "name": "tool",
    "description": FORGE_DESCRIPTION,
    "parameters": FORGE_SCHEMA,
}


async def respond(items, tools):
    for attempt in range(4):
        try:
            r = (
                await client.responses.create(model=MODEL, input=items, tools=tools)
                if tools
                else await client.responses.create(model=MODEL, input=items)
            )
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


async def gen_tasks(n):
    r = await respond(
        [
            {
                "role": "user",
                "content": f"Write {n} diverse, realistic chat requests that different professionals (sales rep, nurse, "
                "analyst, logistics lead, teacher, finance) might send an assistant, each asking to SEE a small visual "
                "summary (cards, stats, a table, a button to ask for more) of data the request itself includes (3-8 "
                "concrete data points in the text). For each also write a short follow-up asking to change it (add, "
                'remove or re-emphasise something). Reply JSON only: [{"request": "...", "followup": "..."}]',
            }
        ],
        None,
    )
    text = r.output_text
    return json.loads(text[text.index("[") : text.rindex("]") + 1])[:n]


def tool_defs(snapshot):
    defs = [FORGE]
    for tool in snapshot.tools:
        version = getattr(tool, "version", None)
        if version is not None:
            defs.append(
                {
                    "type": "function",
                    "name": version.name,
                    "description": version.description,
                    "parameters": dict(version.args_schema),
                }
            )
    return defs


async def turn(belt, history, text, stats):
    history.append({"role": "user", "content": text})
    shown = None
    for _ in range(10):
        snapshot = await belt.snapshot()
        r = await respond(
            [{"role": "system", "content": SYSTEM}] + history, tool_defs(snapshot)
        )
        history += [i.model_dump(exclude_none=True) for i in r.output]
        calls = [i for i in r.output if i.type == "function_call"]
        if not calls:
            stats["final_text"] = r.output_text[:300]
            break
        stats["rounds"] += 1
        by_name = {t.name: t for t in snapshot.tools}
        for c in calls:
            try:
                args = json.loads(c.arguments)
            except ValueError:
                args = {}
            tool = by_name.get(c.name)
            res = (
                await tool.run(args)
                if tool
                else {
                    "context": json.dumps({"ok": False, "error": f"no tool {c.name}"}),
                    "extra_kwargs": {},
                }
            )
            body = res["context"] if isinstance(res, dict) else str(res)
            art = (
                (res.get("extra_kwargs") or {}).get("ui_artifact")
                if isinstance(res, dict)
                else None
            )
            if isinstance(art, dict) and art.get("kind") == "declarative":
                shown = art
            low = body[:4000]
            stats.setdefault("trace", []).append((c.name, low[:600]))
            for rule in (
                "unknown_component",
                "unknown_prop",
                "missing_prop",
                "prop_type",
                "prop_enum",
                "binding_path",
                "unknown_slot",
                "unknown_event",
                "unknown_action",
                "surface_orphan",
                "surface_ref",
                "ui_mode",
                "surface_html",
                "surface_external",
                "surface_patch",
                "surface_action",
                "no_catalog",
                "unknown_field",
            ):
                if f'"{rule}"' in low or f"[{rule}]" in low:
                    stats["refusals"].append(rule)
            if '"ok":false' in body.replace(" ", "") and not any(
                r in low
                for r in ("unknown_", "missing_", "prop_", "surface_", "binding_")
            ):
                stats["other_errors"].append(low[:200])
            history.append(
                {"type": "function_call_output", "call_id": c.call_id, "output": body}
            )
        if shown:
            # let the model close with a text answer in the same turn if it wants one
            r2 = await respond([{"role": "system", "content": SYSTEM}] + history, None)
            history += [i.model_dump(exclude_none=True) for i in r2.output]
            break
    return shown


async def run_one(i, task):
    clock, ids = FakeClock(), SequentialIds()
    services = AdaptiveServices(
        store=MemoryToolStore(clock),
        executor=SandboxToolExecutor(FakeSandbox(), clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
    )
    ctx = SimpleNamespace(
        tenant_id="t", user_id=f"u{i}", run_id=f"r{i}", thread_id=f"th{i}"
    )
    belt = services.toolbelt(ctx, (), DESIGN)
    history, stats = [], {"rounds": 0, "refusals": [], "other_errors": []}
    t0 = time.time()
    first = await turn(belt, history, task["request"], stats)
    stats["first_ok"], stats["first_rounds"] = bool(first), stats["rounds"]
    follow = None
    if first:
        before = stats["rounds"]
        follow = await turn(belt, history, task["followup"], stats)
        stats["follow_rounds"] = stats["rounds"] - before
    book = services.book_for(ctx)
    stats["follow_ok"] = bool(follow)
    stats["in_place"] = bool(follow and follow.get("mutates") and len(book.live) == 1)
    stats["live"] = [a.artifact_id for a in book.live]
    stats["seconds"] = round(time.time() - t0, 1)
    stats["task"] = task
    live = book.live[0] if book.live else None
    stats["final_surface"] = json.loads(live.source) if live else None
    return stats


async def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = await gen_tasks(N)
    results = await asyncio.gather(*[run_one(i, t) for i, t in enumerate(tasks)])
    cost = (
        (usage["in"] - usage["cached"]) / 1e6 * PRICE[0]
        + usage["cached"] / 1e6 * PRICE[2]
        + usage["out"] / 1e6 * PRICE[1]
    )
    refusals: dict[str, int] = {}
    for r in results:
        for rule in r["refusals"]:
            refusals[rule] = refusals.get(rule, 0) + 1
    summary = {
        "n": len(results),
        "first_turn_surface": sum(r["first_ok"] for r in results),
        "followup_surface": sum(bool(r.get("follow_ok")) for r in results),
        "followup_in_place": sum(bool(r.get("in_place")) for r in results),
        "rounds_first": [r["first_rounds"] for r in results],
        "rounds_follow": [r.get("follow_rounds") for r in results],
        "refusals_seen_by_model": refusals,
        "other_errors": [e for r in results for e in r["other_errors"]][:6],
        "seconds": [r["seconds"] for r in results],
        "usage": usage,
        "cost_usd": round(cost, 3),
    }
    print(json.dumps(summary, indent=1))
    json.dump(
        {"summary": summary, "results": results},
        open(f"{OUT}/live_results.json", "w"),
        indent=1,
    )


asyncio.run(main())
