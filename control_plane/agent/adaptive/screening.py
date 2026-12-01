"""Screening what enters (and what a model asks for after) a model call.

``ModelPathScreen`` sits beside the loop (``engine.AdaptiveRun``), driven by
``GatewayHygiene`` (``connectors.llm.hygiene``): the guard model labels the
text that is NEW to the model this round (the user's message on the first round,
tool results after a tool step) and the per-source policy decides.

Two modes, per source:

- ``inline``: screen first (at most ``budget_ms``), then call the model. A block
  withholds that text from the model (it is replaced by a notice); a blocked
  user message ends the round with a refusal and no model call.
- ``parallel``: the guard runs while the model runs. After the model call
  finishes the round waits at most ``budget_ms`` more; a block drops the tool
  calls the model made (the model did see the text, but nothing it asked for is
  executed). The usual added latency is zero, because a small guard model is
  faster than the main model.

Off unless ``AdaptiveRun`` is given a hygiene with a guard and a source that is
on. No wording is read here: the labels come from the guard model.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from control_plane.connectors.llm.hygiene import GatewayHygiene, Screened

#: a parallel guard may run this long beside the model call; what the turn
#: waits for AFTER the model call is the policy's ``budget_ms``
PARALLEL_CEILING_MS = 20_000

WITHHELD = "[withheld by the safety guard: {why}. Tell the user it was withheld.]"
REFUSAL = (
    "I can't continue with this: the safety guard flagged the content ({why}). "
    "Nothing was run."
)


@dataclasses.dataclass(frozen=True)
class Fresh:
    """One piece of text new to the model this round."""

    source: str
    #: ``ToolMessage.tool_call_id`` or ``"human"``
    key: str
    text: str


@dataclasses.dataclass
class RoundScreen:
    """The running screen of one model round."""

    items: list[Fresh]
    tasks: dict[str, "asyncio.Task[Screened]"]
    withheld: dict[str, str] = dataclasses.field(default_factory=dict)
    blocked: Optional[str] = None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def fresh_texts(messages: list) -> list[Fresh]:
    """What is new to the model: the tool results after its last message, or,
    when the conversation ends with the user's message, that message. The
    ``tool`` meta-tool's own results are the harness's, not an outside source."""
    tail: list[Fresh] = []
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            if message.name != "tool":
                tail.append(
                    Fresh("tool_output", message.tool_call_id, _text(message.content))
                )
            continue
        if not tail and isinstance(message, HumanMessage):
            return [Fresh("user_input", "human", _text(message.content))]
        break
    return [f for f in tail if f.text]


class ModelPathScreen:
    def __init__(self, hygiene: GatewayHygiene) -> None:
        self.hygiene = hygiene

    @property
    def active(self) -> bool:
        return self.hygiene.screening

    def start(self, messages: list) -> Optional[RoundScreen]:
        """Begin screening this round's fresh text (guard calls run as tasks)."""
        if not self.active:
            return None
        items = [
            f for f in fresh_texts(messages) if self.hygiene.policy_for(f.source).screen
        ]
        if not items:
            return None
        tasks = {
            f.key: asyncio.ensure_future(
                self.hygiene.screen_source(
                    f.source,
                    f.text,
                    budget_ms=(
                        PARALLEL_CEILING_MS
                        if self.hygiene.policy_for(f.source).mode == "parallel"
                        else None
                    ),
                )
            )
            for f in items
        }
        return RoundScreen(items, tasks)

    async def settle(self, screen: RoundScreen, mode: str) -> None:
        """Collect the guard on the items of ``mode`` and record what they
        decided. Inline: each guard call already ran under its policy budget.
        Parallel: wait at most the policy budget now (the model call is done),
        then apply the policy's fail-open/closed rule to a guard still running.
        The time spent waiting is the latency this added."""
        wanted = [
            f for f in screen.items if self.hygiene.policy_for(f.source).mode == mode
        ]
        if not wanted:
            return
        started = time.perf_counter()
        results: dict[str, Screened] = {}
        if mode == "inline":
            for f in wanted:
                results[f.key] = await screen.tasks[f.key]
        else:
            budget = max(self.hygiene.policy_for(f.source).budget_ms for f in wanted)
            pending_tasks = [screen.tasks[f.key] for f in wanted]
            await asyncio.wait(pending_tasks, timeout=budget / 1000)
            for f in wanted:
                task = screen.tasks[f.key]
                if task.done() and not task.cancelled():
                    results[f.key] = task.result()
                    continue
                task.cancel()
                policy = self.hygiene.policy_for(f.source)
                self.hygiene.stats.timeouts += 1
                self.hygiene.by_source.setdefault(
                    f.source, type(self.hygiene.stats)()
                ).timeouts += 1
                results[f.key] = Screened(
                    policy.fail_open, "timeout", float(policy.budget_ms)
                )
        waited = (time.perf_counter() - started) * 1000
        for f in wanted:
            result = results[f.key]
            if result.allow:
                continue
            why = result.category or result.status
            if f.source == "user_input" or mode == "parallel":
                screen.blocked = why
            else:
                screen.withheld[f.key] = why
        self.hygiene.note_added(
            wanted[0].source if len(wanted) == 1 else "mixed", waited
        )

    @staticmethod
    def discard(screen: Optional[RoundScreen]) -> None:
        """Cancel guard calls still running (the round ended another way)."""
        if screen is not None:
            for task in screen.tasks.values():
                if not task.done():
                    task.cancel()

    @staticmethod
    def apply_withheld(messages: list, screen: Optional[RoundScreen]) -> list:
        """``messages`` with withheld tool results replaced by a notice."""
        if screen is None or not screen.withheld:
            return messages
        out = []
        for message in messages:
            if (
                isinstance(message, ToolMessage)
                and message.tool_call_id in screen.withheld
            ):
                message = message.model_copy(
                    update={
                        "content": WITHHELD.format(
                            why=screen.withheld[message.tool_call_id]
                        )
                    }
                )
            out.append(message)
        return out

    @staticmethod
    def refusal(why: str, base: Optional[AIMessage] = None) -> AIMessage:
        """The assistant message that replaces a blocked round. It carries no
        tool calls, so nothing the model asked for runs."""
        text = REFUSAL.format(why=why)
        if base is None:
            return AIMessage(content=text)
        keep = {
            k: v
            for k, v in (base.additional_kwargs or {}).items()
            if k in ("run_id", "runId", "message_id", "timestamp")
        }
        return base.model_copy(
            update={
                "content": text,
                "tool_calls": [],
                "invalid_tool_calls": [],
                "additional_kwargs": keep,
            }
        )


__all__ = ["Fresh", "ModelPathScreen", "RoundScreen", "fresh_texts"]
