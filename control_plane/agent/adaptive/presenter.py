"""The presenter: a second model that builds a card while the agent writes its answer.

Inline, the agent that answers also writes the card's code, one after the other, so the answer
waits for the card (or the card for the answer). With the ``sidecar`` presenter the agent calls
``present`` once it has the data: the call returns at once, a presenter model builds the card from
the same results in parallel, and the card reaches the screen through the very same checks
(``UiPipeline``) as a card the agent wrote. The agent carries on and writes its answer.

The agent decides when a card is worth showing (it is its call to ``present``); nothing forces one.
The presenter sees everything the agent saw: the whole conversation, every result of the turn in
full, the design system and the cards already on screen. It reads numbers from the data handles,
never from prose, so card and answer cannot drift. A presenter that fails leaves the answer alone:
the card simply does not appear.

Pure of any client or domain; the model and the pipeline are injected.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Optional, Sequence

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.ui.results import ResultBook, text_of
from control_plane.agent.tools.base import BaseTool, Need
from control_plane.agent.tools.spec import ToolSpec

logger = get_logger(__name__)

PRESENT = "present"
#: the event that says work beside the answer began or ended (the voice plugins and the UI read it)
BACKGROUND = "adaptive_background"

#: how many times a refused card is repaired before the presenter gives up
RETRIES = 2
#: a presenter that takes longer than this is abandoned (the answer never waits for it)
TIMEOUT_S = 120.0

SYSTEM = """You build one card for the screen of a user who is talking to an assistant. You do not talk to the user: \
the assistant writes the answer, you write the card that goes with it.

You are given the whole conversation, the data the assistant has already pulled (each result under a handle such as \
r2), what card the assistant asked for, and the cards already on screen. Return ONE card:
- kind: "react" for anything with several numbers or any interaction, "html" only for a small static display, \
"none" when no card is worth showing (the whole answer is one fact or a plain statement): then leave the other \
fields empty.
- source: the card's source. For react, a TSX file with one default-exported component; import components only from \
'@design-system' and hooks only from 'react'. Style only with the design system's tokens and components.
- data: the results the card shows, as a list of {name, handle}. The source reads each one as DATA.<name>. NEVER \
type values from the data into the source and never declare DATA yourself: write the layout, labels, formatting, \
sorting and charts, and read every figure from DATA. This is what keeps the card exactly equal to the data.
- artifact_id: reuse the id of a card on screen to update that card in place, else leave it empty.
- summary: one or two plain sentences saying what the card shows and what it offers (its headline figure, what the rows are, which buttons it has). It is for the assistant and the voice that speaks for it, so they can talk about the card afterwards; the user never sees it. No code, no handles.
Lead with the answer (a headline figure or a callout), then the detail. Short plain labels, no technical words, no \
database or tool names anywhere. If the card has buttons or form fields, they call sendIntent with one plain \
sentence that says what the user just did. Make it look finished."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "source", "data", "artifact_id", "summary"],
    "properties": {
        "summary": {"type": "string"},
        "kind": {"type": "string", "enum": ["react", "html", "none"]},
        "source": {"type": "string"},
        "artifact_id": {"type": "string"},
        "data": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "handle"],
                "properties": {
                    "name": {"type": "string"},
                    "handle": {"type": "string"},
                },
            },
        },
    },
}

GUIDE = """### Cards are built for you
When what you found deserves a card (more than one fact, a list, a ranking, a plan, a form, anything the user \
will act on), call `present` ONCE with a short `intent`: the shape and the point of the card ("ranking of payers \
by restriction, the most restrictive first"). It returns at once and a presenter builds the card from your results \
while you go on. Do not write card code yourself, do not call `present` before you have the data, and never mention \
the card, the presenter or this tool in your answer. To change a card that is on screen, call `present` with its \
`artifact_id`. A one-fact answer needs no card. This replaces any instruction above to build a card yourself."""


def card_rules() -> str:
    """The rules a card is checked against, written from the checker's own lists so they never drift."""
    from control_plane.agent.adaptive.ui.react_check import (
        ALLOWED_HOOKS,
        FORBIDDEN_BARE,
        FORBIDDEN_IDS,
    )

    by_reason: dict[str, list[str]] = {}
    for name, reason in FORBIDDEN_IDS.items():
        by_reason.setdefault(reason, []).append(name)
    lines = [
        "Rules your card is checked against (a card that breaks one is refused and shown to no one):",
        "- artifact_id: lowercase letters, digits and underscores, starting with a letter; leave it empty for a new card.",
        "- react: one default-exported component; import components only from '@design-system' (named above) and "
        f"hooks only from 'react' ({', '.join(sorted(ALLOWED_HOOKS))}).",
        "- Style only with the `style` prop and var(--token) from the design system: no raw hex, rgb or named "
        "colors, no raw px sizes. No scripts, handlers, external urls, iframes or links.",
        "- Never use these as names, variables or properties anywhere in the source:",
    ]
    for reason, names in by_reason.items():
        lines.append(f"    {', '.join(sorted(names))}  ({reason})")
    lines.append(
        f"- These are only refused as bare variable names (a CSS key like top is fine): {', '.join(sorted(FORBIDDEN_BARE))}; "
        "name your variables something else (topItem, historyRows)."
    )
    lines.append(
        "- A card that is blank or nearly empty is refused: give it a heading and real, labelled values."
    )
    return "\n".join(lines)


def _message_text(message: Any) -> tuple[str, str]:
    """(role, text) of a message given as an object or as a stored dict."""
    if isinstance(message, Mapping):
        data = message.get("data") or {}
        return str(message.get("type") or data.get("type") or ""), text_of(
            data.get("content", message.get("content"))
        )
    return str(getattr(message, "type", "")), text_of(getattr(message, "content", ""))


def _tool_calls(message: Any) -> list[Mapping[str, Any]]:
    if isinstance(message, Mapping):
        data = message.get("data") or {}
        calls = data.get("tool_calls") or message.get("tool_calls")
    else:
        calls = getattr(message, "tool_calls", None)
    return [c for c in (calls or []) if isinstance(c, Mapping)]


def conversation_text(messages: Sequence[Any], results: Optional[ResultBook]) -> str:
    """The conversation as lines, whole: what was said, what the assistant ran (so the card is built
    from the same query the answer rests on) and what came back. A tool's result that is already under
    a handle is named by that handle (the data is given in full under 'Data' below)."""
    held = {tool for _, tool, _ in results.items()} if results is not None else set()
    lines: list[str] = []
    for message in messages:
        role, text = _message_text(message)
        name = getattr(message, "name", None) or (
            message.get("name") if isinstance(message, Mapping) else None
        )
        for call in _tool_calls(message):
            if call.get("name") == PRESENT:
                continue  # asking for this card is not part of what the card is about
            args = json.dumps(call.get("args") or {}, ensure_ascii=False, default=str)
            lines.append(f"[Assistant ran {call.get('name')} with {args}]")
        if role == "tool":
            if name in held and "[result r" in text:
                note = text[text.rfind("[result r") :]
                lines.append(f"[{name} returned data: {note.strip()}]")
            elif text.strip():
                lines.append(f"[{name or 'tool'} returned] {text.strip()}")
        elif text.strip():
            who = {"human": "User", "ai": "Assistant"}.get(
                role, role.title() or "System"
            )
            lines.append(f"{who}: {text.strip()}")
    return "\n".join(lines)


def on_screen(book: Any) -> str:
    """What the user is looking at, for the agent's next turn: each live card and what it shows."""
    live = list(getattr(book, "live", ()) or ())
    if not live:
        return ""
    notes = getattr(book, "notes", {}) or {}
    lines = [
        f"- {a.artifact_id} (v{a.version}): "
        + (notes.get(a.artifact_id) or "a card you built")
        for a in live
    ]
    return (
        "On the user's screen now (talk about these as things they can see; update one by its id):\n"
        + "\n".join(lines)
    )


def data_text(results: ResultBook) -> str:
    """Every result in full, under its handle."""
    blocks = []
    for handle, tool, value in results.items():
        blocks.append(
            f"{results.note(handle)}\n{json.dumps(value, ensure_ascii=False, default=str)}"
        )
    return "\n\n".join(blocks) or "(no data results yet)"


@dataclass(frozen=True)
class Presented:
    """A card that is on screen, and what it shows."""

    artifact: Any
    summary: str

    @property
    def artifact_id(self) -> str:
        return self.artifact.artifact_id


@dataclass
class PresentJob:
    intent: str
    artifact_id: str = ""
    conversation: Sequence[Any] = ()


class Presenter:
    """Writes one card for a job and gets it through the UI checks; None when it cannot."""

    def __init__(
        self,
        model: Any,
        ui: Any,
        design: Optional[DesignSystem],
        results: ResultBook,
        *,
        kinds: Sequence[str] = ("react", "html"),
        retries: int = RETRIES,
        max_output_tokens: int = 32000,
    ) -> None:
        self.model, self.ui, self.design, self.results = model, ui, design, results
        self.kinds = tuple(kinds)
        self.retries = retries
        self.max_output_tokens = max_output_tokens

    def system(self) -> str:
        design = self.design.describe() if self.design is not None else ""
        return (
            f"{SYSTEM}\n\nAllowed kinds: {', '.join(self.kinds)}.\n\n"
            f"{card_rules()}\n\n{design}"
        ).strip()

    def user(self, job: PresentJob) -> str:
        live = ", ".join(f"{a.artifact_id} v{a.version}" for a in self.ui.book.live)
        ask = (
            f"The assistant asked for this card: {job.intent}"
            if job.intent
            else "Nobody asked for a card: decide whether the answer to the user's latest request "
            "deserves one (several facts, a list, a ranking, a plan, a form, anything to act on). "
            'If one fact or a plain statement is the whole answer, return kind "none". If your card '
            "changes one that is on screen, return that card's artifact_id."
        )
        update = (
            f"\nUpdate the card with id {job.artifact_id}." if job.artifact_id else ""
        )
        return (
            f"Conversation:\n{conversation_text(job.conversation, self.results)}\n\n"
            f"Data:\n{data_text(self.results)}\n\n"
            f"Cards on screen: {live or 'none'}\n\n{ask}{update}"
        )

    async def present(self, job: PresentJob) -> Optional[Presented]:
        system, user, feedback = self.system(), self.user(job), ""
        default_id = job.artifact_id or f"card_{uuid.uuid4().hex[:6]}"
        for attempt in range(1 + self.retries):
            reply = await self.model.json(
                purpose="present",
                system=system,
                user=user + feedback,
                schema=SCHEMA,
                max_output_tokens=self.max_output_tokens,
            )
            card = reply.data
            if card.get("kind") == "none":
                return None  # not every answer deserves a card
            raw: dict[str, Any] = {
                "kind": card["kind"],
                "source": card["source"],
                "data": {d["name"]: d["handle"] for d in card.get("data") or []},
            }
            if card.get("artifact_id"):
                raw["artifact_id"] = card["artifact_id"]
            if not raw["data"]:
                del raw["data"]
            outcome = await self.ui.process(
                raw, default_id=default_id, commit=True, kinds=self.kinds
            )
            if outcome.ok and outcome.artifact is not None:
                summary = str(card.get("summary") or "").strip()
                if summary:
                    self.ui.book.notes[outcome.artifact.artifact_id] = summary
                return Presented(outcome.artifact, summary)
            feedback = (
                "\n\nYour previous card was refused. Fix every item below and return "
                f"the corrected card:\n{outcome.message()}"
            )
            logger.info(
                "[presenter] card refused (attempt %d): %s", attempt + 1, feedback[:200]
            )
        return None


class PresenterHub:
    """The presenter jobs of one turn: start them, hold their events for the stream, wait for them at the end."""

    def __init__(
        self,
        presenter: Presenter,
        *,
        max_jobs: int = 3,
        max_auto: int = 6,
        timeout_s: float = TIMEOUT_S,
    ) -> None:
        self.presenter = presenter
        self.max_jobs = max_jobs
        self.max_auto = max_auto
        self.timeout_s = timeout_s
        self._tasks: set[asyncio.Task] = set()
        self._started = 0
        self._ready: list[dict[str, Any]] = []
        #: the harness starts one job per new data result and keeps the latest (see ``auto``)
        self._auto_task: Optional[asyncio.Task] = None
        self._auto_started = 0
        self._auto_card = ""
        #: told when an event is ready, so the turn can put it on the stream at once
        self.on_ready: Optional[Callable[[], None]] = None

    def start(self, job: PresentJob) -> bool:
        """Begin a job in the background; False when the turn's limit is reached."""
        if self._started >= self.max_jobs:
            return False
        self._started += 1
        self._spawn(job, auto=False)
        return True

    def auto(self, job: PresentJob) -> bool:
        """New data arrived and nobody asked for a card: the presenter decides whether the data
        deserves one. The newest data wins (an earlier, still-running job is dropped), and a card an
        earlier job already showed is updated in place rather than copied."""
        if self._auto_started >= self.max_auto:
            return False
        self._auto_started += 1
        if self._auto_task is not None and not self._auto_task.done():
            self._auto_task.cancel()
        if self._auto_card and not job.artifact_id:
            job = replace(job, artifact_id=self._auto_card)
        self._auto_task = self._spawn(job, auto=True)
        return True

    def _push(self, event: dict[str, Any]) -> None:
        self._ready.append(event)
        if self.on_ready is not None:
            self.on_ready()

    def _spawn(self, job: PresentJob, *, auto: bool) -> asyncio.Task:
        self._push(
            {
                "event_type": BACKGROUND,
                "state": "started",
                "what": "card",
                #: the harness started it (the presenter has not decided there is a card) or it was asked for
                "auto": auto,
            }
        )
        task = asyncio.create_task(self._run(job, auto), name="presenter")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run(self, job: PresentJob, auto: bool = False) -> None:
        done: dict[str, str] = {}
        try:
            presented = await asyncio.wait_for(
                self.presenter.present(job), self.timeout_s
            )
            if presented is not None:
                artifact = presented.artifact
                # shaped like a tool result that carried the card, so it goes down the same path
                self._push(
                    {
                        "event_type": "tool_result",
                        "message": {
                            "data": {
                                "additional_kwargs": {
                                    "ui_artifact": artifact.to_event()
                                }
                            }
                        },
                    }
                )
                done = {
                    "artifact_id": artifact.artifact_id,
                    "summary": presented.summary,
                }
                if auto:
                    self._auto_card = artifact.artifact_id
        except asyncio.CancelledError:
            raise
        except (
            Exception
        ) as error:  # a presenter never fails the turn: the answer stands
            logger.warning("[presenter] no card: %s: %s", type(error).__name__, error)
        finally:
            self._push(
                {"event_type": BACKGROUND, "state": "done", "what": "card", **done}
            )

    @property
    def pending(self) -> bool:
        return bool(self._tasks)

    def drain(self) -> list[dict[str, Any]]:
        out, self._ready = self._ready, []
        return out

    async def wait(self) -> list[dict[str, Any]]:
        """The turn is ending: let the running jobs finish (up to their timeout), then hand over the rest."""
        if self._tasks:
            await asyncio.wait(set(self._tasks), timeout=self.timeout_s)
        return self.drain()

    def cancel(self) -> None:
        for task in list(self._tasks):
            task.cancel()


class PresentTool(BaseTool):
    """``present(intent, artifact_id?)``: ask for a card; returns at once."""

    name = PRESENT
    read_only = True  # it only draws
    needs = {"conversation": Need.CONVERSATION}

    def __init__(self, hub: PresenterHub) -> None:
        self.hub = hub
        self.spec = ToolSpec(
            PRESENT,
            "Show the user a card built from the data you have pulled. Returns at once; the card "
            "appears by itself. Give a short intent: the shape and the point of the card. Pass "
            "artifact_id to update a card already on screen.",
            args_schema={
                "type": "object",
                "properties": {
                    "intent": {"type": "string"},
                    "artifact_id": {"type": "string"},
                },
                "required": ["intent"],
            },
        )

    async def run(self, args: dict[str, Any], config: Any = None) -> Any:
        conversation = (args.get("conversation") or {}).get("messages") or []
        started = self.hub.start(
            PresentJob(
                intent=str(args.get("intent") or "").strip(),
                artifact_id=str(args.get("artifact_id") or "").strip(),
                conversation=list(conversation),
            )
        )
        text = (
            "The card is being built and will appear by itself on the user's screen: you may "
            "say you have put it there. Write your answer now."
            if started
            else "No more cards can be built in this turn. Answer in text."
        )
        return {"context": text, "extra_kwargs": {}}


AUTO_GUIDE = """### Cards are built for you
When your results deserve a card (several facts, a list, a ranking, a plan, a form, anything the user will act \
on), the system builds it beside your answer from the very same results: you do not write card code, you do not \
call a tool for it and you do not wait for it. Write your answer straight after you have the data. Never mention \
the card, a presenter or this mechanism, and do not say where anything appears. A one-fact answer needs no card. \
This replaces any instruction above to build a card yourself."""


@dataclass
class PresenterSetup:
    """What the add-on needs to run the presenter for a turn.

    ``tool`` is what the agent calls to ask for a card (``presenter_start: agent``); None when the harness
    starts the presenter itself on each new data result (``presenter_start: auto``).
    """

    tool: Optional[PresentTool]
    hub: PresenterHub
    prompt: str = field(default=GUIDE)
    auto: bool = False


def build(
    model: Any,
    ui: Any,
    design: Optional[DesignSystem],
    results: ResultBook,
    *,
    kinds: Sequence[str] = ("react", "html"),
    max_jobs: int = 3,
    timeout_s: float = TIMEOUT_S,
    auto: bool = False,
) -> PresenterSetup:
    """The sidecar presenter for one turn (the kernel's ``presenter: sidecar``)."""
    hub = PresenterHub(
        Presenter(model, ui, design, results, kinds=kinds),
        max_jobs=max_jobs,
        timeout_s=timeout_s,
    )
    if auto:
        return PresenterSetup(None, hub, AUTO_GUIDE, auto=True)
    return PresenterSetup(PresentTool(hub), hub)


__all__ = [
    "BACKGROUND",
    "AUTO_GUIDE",
    "GUIDE",
    "card_rules",
    "PRESENT",
    "PresentJob",
    "PresentTool",
    "Presented",
    "Presenter",
    "PresenterHub",
    "PresenterSetup",
    "build",
    "conversation_text",
    "data_text",
    "on_screen",
]
