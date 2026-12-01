"""Runs as the learner reads them: a fold of the event log, by run.

Pure. ``digests`` turns the envelopes of one scope's log into one ``RunDigest``
per run (request, steps with arguments and output previews, skills that were in
context, final answer, rounds, how it ended). It also summarizes a finished
turn from stored message dicts (``turn_summary``), which is how the runtime
fills ``run_started.request`` and ``run_finished.answer``.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Iterable, Mapping, Optional

from control_plane.agent.adaptive.domain.events import (
    Envelope,
    RunFinished,
    RunStarted,
    ToolCall,
    ToolResult,
)
from control_plane.agent.adaptive.learning.domain.events import SkillLoadedEvent


@dataclasses.dataclass
class Step:
    call_id: str
    tool: str
    seq: int
    args: Optional[dict] = None
    args_hash: str = ""
    ok: Optional[bool] = None
    output: str = ""
    summary: str = ""
    duration_ms: int = 0
    error_kind: str = ""
    version_hash: str = ""

    @property
    def text(self) -> str:
        """What the system said back (output when captured, else the summary)."""
        return self.output or self.summary


@dataclasses.dataclass
class RunDigest:
    run_id: str
    request: str = ""
    answer: str = ""
    rounds: int = 0
    reason: str = ""
    started_seq: int = 0
    finished_seq: int = 0
    steps: list[Step] = dataclasses.field(default_factory=list)
    skills: dict[str, str] = dataclasses.field(default_factory=dict)  # name -> hash

    @property
    def finished(self) -> bool:
        return self.finished_seq > 0

    @property
    def ok_steps(self) -> list[Step]:
        return [s for s in self.steps if s.ok]

    @property
    def failed_steps(self) -> list[Step]:
        return [s for s in self.steps if s.ok is False]

    def step(self, call_id: str) -> Optional[Step]:
        return next((s for s in self.steps if s.call_id == call_id), None)


def digests(envelopes: Iterable[Envelope]) -> dict[str, RunDigest]:
    """One digest per run id in log order. Events without a run id (a worker's
    own bookkeeping) are skipped."""
    runs: dict[str, RunDigest] = {}
    calls: dict[tuple[str, str], Step] = {}
    for env in envelopes:
        run_id = env.run_id
        if not run_id:
            continue
        run = runs.setdefault(run_id, RunDigest(run_id))
        if env.type == RunStarted.TYPE:
            body = env.body
            assert isinstance(body, RunStarted)
            run.request = body.request or run.request
            run.started_seq = env.seq
        elif env.type == RunFinished.TYPE:
            body = env.body
            assert isinstance(body, RunFinished)
            run.reason, run.answer, run.rounds = body.reason, body.answer, body.rounds
            run.finished_seq = env.seq
        elif env.type == ToolCall.TYPE:
            body = env.body
            assert isinstance(body, ToolCall)
            step = Step(
                body.call_id,
                body.tool,
                env.seq,
                args=body.args,
                args_hash=body.args_hash,
                version_hash=body.hash,
            )
            run.steps.append(step)
            calls[(run_id, body.call_id)] = step
        elif env.type == ToolResult.TYPE:
            body = env.body
            assert isinstance(body, ToolResult)
            found = calls.get((run_id, body.call_id))
            if found is not None:
                found.ok = body.ok
                found.output = body.output
                found.summary = body.summary
                found.duration_ms = body.duration_ms
                found.error_kind = body.error_kind
        elif env.type == SkillLoadedEvent.TYPE:
            body = env.body
            assert isinstance(body, SkillLoadedEvent)
            run.skills[body.skill] = body.hash
    return runs


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") in (
                "text",
                "output_text",
            ):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def turn_summary(messages: Iterable[Mapping[str, Any]]) -> tuple[str, str, int]:
    """``(request, answer, rounds)`` of the last turn in stored message dicts
    (``messages_to_dict`` shape): the last human message, the last assistant
    text after it, and the number of assistant messages after it (model
    rounds)."""
    items = list(messages)

    def kind(m: Mapping[str, Any]) -> str:
        return str(m.get("type", ""))

    def data(m: Mapping[str, Any]) -> Mapping[str, Any]:
        d = m.get("data", m)
        return d if isinstance(d, Mapping) else {}

    last_human = max((i for i, m in enumerate(items) if kind(m) == "human"), default=-1)
    request = text_of(data(items[last_human]).get("content")) if last_human >= 0 else ""
    turn = items[last_human + 1 :]
    ai = [m for m in turn if kind(m) == "ai"]
    answer = ""
    for m in reversed(ai):
        text = text_of(data(m).get("content")).strip()
        if text:
            answer = text
            break
    return request, answer, len(ai)


def render_digest(run: RunDigest, *, output_chars: int = 400) -> str:
    """A compact, model-readable account of one run (data, not instructions)."""
    lines = [f"RUN {run.run_id}: {run.rounds} model rounds, ended {run.reason}"]
    lines.append(f"request: {run.request[:600]}")
    for step in run.steps:
        status = "ok" if step.ok else ("FAILED" if step.ok is False else "?")
        args = json.dumps(step.args, ensure_ascii=False)[:500] if step.args else "-"
        lines.append(
            f"- [{step.call_id}] {step.tool} args={args} -> {status}: "
            f"{step.text[:output_chars].replace(chr(10), ' ')}"
        )
    lines.append(f"final answer: {run.answer[:600]}")
    return "\n".join(lines)


__all__ = ["RunDigest", "Step", "digests", "render_digest", "turn_summary"]
