"""Live run: the real model starts with NO tools, creates its own UI tool and shows/evolves cards
through it, under the real gate (static + Chromium render + vision screener); then evolves them.

Dev script (not a test): from src/, with LLM env and LIVE_OUT holding runtime.js built by build.sh:
  with-llm-env.sh uv run --with playwright==1.62.0 python ../tests/unit/control_plane/agent/adaptive/ui/runtime/live_run.py [N]
"""

import asyncio
import base64
import json
import os
import re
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
from control_plane.agent.adaptive.ui.probe import PlaywrightProbe
from control_plane.agent.adaptive.ui.quality import QualityGate
from control_plane.agent.adaptive.ui.screener import vision_screener

OUT = os.environ.get(
    "LIVE_OUT", "/tmp/adaptive-ui-live"
)  # holds runtime.js (build.sh) and receives live_results.json
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODEL = os.environ["HARNESS_MAIN_MODEL"]
PRICE = (2.00, 10.00, 0.10)  # in, out, cached in, per 1M tokens
client = AsyncOpenAI(
    base_url=os.environ["AZURE_OPENAI_BASE_URL"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)
usage = {"in": 0, "out": 0, "cached": 0, "calls": 0}

TOKENS = {
    "text": "#1b2430",
    "text-muted": "#5a6577",
    "surface": "#ffffff",
    "surface-alt": "#f3f5f8",
    "accent": "#2457d6",
    "accent-contrast": "#ffffff",
    "border": "#d5dae3",
    "radius-md": "10px",
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "font-size-sm": "13px",
    "font-size-md": "15px",
    "font-size-lg": "18px",
    "font-size-xl": "26px",
}
COMPONENTS = ("Card", "Stack", "Row", "Stat", "Badge", "Text", "Button", "List")
DESIGN = DesignSystem(tuple(sorted(TOKENS.items())), COMPONENTS)
PROPS = (
    "Component props: Card(title?, children); Stack(gap: 'sm'|'md'|'lg', children) vertical; "
    "Row(children) wrapping horizontal; Stat(label, value, unit?); Badge(tone?: 'neutral'|'accent', children); "
    "Text(muted?, children); Button(onClick, children); List(items: string[]). "
    "Type 'tone' and 'gap' values exactly as listed. Phone width (360px): keep it compact."
)
SYSTEM = (
    compose("You are a concise assistant for field professionals.", DESIGN)
    + "\n"
    + PROPS
)
TOOL = {
    "type": "function",
    "name": "tool",
    "description": FORGE_DESCRIPTION,
    "parameters": FORGE_SCHEMA,
}


async def respond(input_items, tools=True):
    kwargs = dict(model=MODEL, input=input_items)
    if tools:
        kwargs["tools"] = [TOOL] if tools is True else tools  # the CREATED tools too
    for attempt in range(4):
        try:
            r = await client.responses.create(**kwargs)
            break
        except Exception as e:  # real 429 -> back off
            if attempt == 3:
                raise
            await asyncio.sleep(2**attempt)
    u = r.usage
    usage["in"] += u.input_tokens
    usage["out"] += u.output_tokens
    usage["cached"] += getattr(u.input_tokens_details, "cached_tokens", 0) or 0
    usage["calls"] += 1
    return r


async def judge(instructions, png):
    b64 = base64.b64encode(png).decode()
    r = await respond(
        [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": instructions},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{b64}",
                    },
                ],
            }
        ],
        tools=False,
    )
    return r.output_text


def make_services():
    clock, ids = FakeClock(), SequentialIds()
    s = AdaptiveServices(
        store=MemoryToolStore(clock),
        executor=SandboxToolExecutor(FakeSandbox(), clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
    )
    return s


async def gen_tasks(n):
    r = await respond(
        [
            {
                "role": "user",
                "content": f"Write {n} diverse, realistic chat requests that different professionals (sales rep, nurse, analyst, "
                "logistics lead, teacher, finance) might send an assistant, each needing a small visual CARD to show "
                "data the request itself includes (put 3-8 concrete data points in the text). For each also write a short "
                "follow-up message asking to change the card (add something, remove something or change emphasis). "
                'Reply JSON only: [{"request": "...", "followup": "..."}]',
            }
        ],
        tools=False,
    )
    text = r.output_text
    return json.loads(text[text.index("[") : text.rindex("]") + 1])[:n]


def spec_of(t):
    return {
        "type": "function",
        "name": t.spec.name,
        "description": t.spec.chat_description or t.spec.name,
        "parameters": t.spec.args_schema,
    }


async def turn(belt, history, text, stats, ctx):
    """One user turn: loop model <-> tools until the model stops calling tools or 8 rounds.
    Tools are the `tool` meta-tool plus whatever the agent has created so far."""
    history.append({"role": "user", "content": text})
    shown = None
    for rnd in range(8):
        created = list((await belt.snapshot()).tools)
        tools = [TOOL] + [spec_of(t) for t in created if t.name != "tool"]
        by_name = {t.name: t for t in created}
        r = await respond(
            [{"role": "system", "content": SYSTEM}] + history, tools=tools
        )
        history += [i.model_dump(exclude_none=True) for i in r.output]
        calls = [i for i in r.output if i.type == "function_call"]
        if not calls:
            break
        for c in calls:
            stats["tool_calls"] += 1
            args = json.loads(c.arguments)
            if c.name == "tool":
                if args.get("op") in ("create", "update"):
                    stats["tool_writes"] = stats.get("tool_writes", 0) + 1
                res = await belt.forge_tool.run(args)
            else:
                res = await by_name[c.name].run(args)
            body = json.loads(res["context"]) if res["context"].startswith("{") else {}
            ui = res["extra_kwargs"].get("ui_artifact")
            if ui and not ui.get("closed"):
                shown = ui
            if body.get("ok") is False:
                found = re.findall(r"\[([a-z_0-9]+)\]", json.dumps(body))
                err = body.get("error", {})
                stats["rejections"].extend(
                    found or [err.get("code", err.get("kind", "?"))]
                )
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": c.call_id,
                    "output": res["context"],
                }
            )
        stats["rounds"] = stats.get("rounds", 0) + 1
        if shown:
            break
    return shown


async def run_one(i, task, probe_lock):
    services = make_services()
    services.quality = QualityGate(probe, vision_screener(judge), widths=(360, 480))
    ctx = SimpleNamespace(
        tenant_id="t", user_id=f"u{i}", run_id=f"r{i}", thread_id=f"th{i}"
    )
    belt = services.toolbelt(ctx, (), DESIGN)
    history, stats = [], {"tool_calls": 0, "rejections": [], "rounds": 0}
    t0 = time.time()
    first = await turn(belt, history, task["request"], stats, ctx)
    stats["first_rounds"] = stats["rounds"]
    stats["first_ok"] = bool(first)
    stats["first_s"] = round(time.time() - t0, 1)
    follow = None
    if first:
        before = stats["rounds"]
        stats["first_rejections"] = list(stats["rejections"])
        writes_before = stats.get("tool_writes", 0)
        follow = await turn(belt, history, task["followup"], stats, ctx)
        stats["follow_rounds"] = stats["rounds"] - before
        stats["follow_tool_writes"] = stats.get("tool_writes", 0) - writes_before
        book = services.book_for(ctx)
        stats["follow_ok"] = bool(follow)
        stats["in_place"] = bool(
            follow and follow.get("mutates") and len(book.live) <= 2
        )
        stats["live_cards"] = [a.artifact_id for a in book.live]
        stats["follow_version"] = follow["version"] if follow else None
    stats["total_s"] = round(time.time() - t0, 1)
    stats["task"] = task
    stats["final_source"] = (follow or first or {}).get("source")
    return stats


probe = None


async def main():
    global probe
    runtime = open(f"{OUT}/runtime.js").read()
    probe = PlaywrightProbe(runtime_js=runtime)
    tasks = await gen_tasks(N)
    print("tasks:", len(tasks), flush=True)
    results = await asyncio.gather(*[run_one(i, t, None) for i, t in enumerate(tasks)])
    cost = (
        (usage["in"] - usage["cached"]) / 1e6 * PRICE[0]
        + usage["cached"] / 1e6 * PRICE[2]
        + usage["out"] / 1e6 * PRICE[1]
    )
    summary = {
        "n": len(results),
        "first_turn_ok": sum(r["first_ok"] for r in results),
        "followup_ok": sum(bool(r.get("follow_ok")) for r in results),
        "followup_in_place": sum(bool(r.get("in_place")) for r in results),
        "rounds_follow": [r.get("follow_rounds") for r in results],
        "follow_tool_writes": [r.get("follow_tool_writes") for r in results],
        "rounds_first": [r["first_rounds"] for r in results],
        "rejections": {
            k: sum(x.count(k) for x in [r["rejections"] for r in results])
            for k in sorted({k for r in results for k in r["rejections"]})
        },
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
