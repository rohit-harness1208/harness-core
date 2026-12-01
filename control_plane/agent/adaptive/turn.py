"""One turn of the adaptive add-on, from the runtime's side.

``AdaptiveAddon.begin_turn`` returns an ``AdaptiveTurn``. The ``deep_agent`` runtime asks
it for what to add to the agent (``middleware``, ``prompt``) and calls it around the
stream:

- ``start``: events before the agent runs (the decisions of an AG-UI client's resume);
- ``observe(item)``: events that go with one streamed item (the UI cards a tool result
  carried, in the shapes the frontend asked for: plain, A2UI, AG-UI);
- ``finish(messages)``: the last events before the run ends (the tool catalog);
- ``fail(error)``: the closing events of a run that raised;
- ``close()``: always, last: what the event log and the learner record about the run.

Everything here existed as the ``adaptive_agent`` runtime's stream loop; it is the same
logic, moved behind the add-on so the loop itself is the ``deep_agent`` runtime.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.events import RunFinished as RunFinishedEvent
from control_plane.agent.adaptive.domain.events import RunStarted
from control_plane.agent.adaptive.learning.domain.digest import turn_summary
from control_plane.agent.adaptive.middleware import AdaptiveTools
from control_plane.agent.adaptive.presenter import BACKGROUND, PresentJob
from control_plane.agent.adaptive.prompt import section
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.ui.modes import effective_modes
from control_plane.agent.adaptive.wire import WireEmitter, catalog_event
from control_plane.agent.adaptive.wire_agui import (
    A2uiTap,
    AguiEncoder,
    WireOptions,
    apply_resume,
    envelope,
)
from control_plane.agent.runtime.base import RuntimeItem
from control_plane.connectors.llm.agent_model import AGENT_USE_CASE
from control_plane.connectors.llm.hygiene import CallTags, tag_config

#: Model rounds one user turn may take (create, test, fix, call, answer ...). A runaway
#: loop ends with a closing message instead of an exception that loses the answer.
MAX_ROUNDS = 40


class AdaptiveTurn:
    """What the runtime needs from the add-on for one turn."""

    def __init__(
        self,
        services: AdaptiveServices,
        context: Any,
        belt: Any,
        design: DesignSystem,
        runner: Any,
        *,
        prompt: str,
        request: str,
        max_rounds: int = MAX_ROUNDS,
        model: Any = None,
        base_prompt: Any = None,
        presenter: Any = None,
        presenter_auto: bool = False,
        status: Any = None,
        status_out: Any = None,
    ) -> None:
        self.services = services
        #: the sidecar presenter's jobs for this turn (None: the agent builds its own cards)
        self.presenter = presenter
        #: the harness starts the presenter on each new data result (else the agent asks with ``present``)
        self._presenter_auto = presenter_auto and presenter is not None
        #: events produced beside the stream (status lines, a card that just landed) go here, in order,
        #: straight onto the stream once the runtime has attached its queue (until then they wait)
        self._side: Optional[asyncio.Queue] = None
        self._waiting: list[RuntimeItem] = []
        #: writes the status lines (started with the turn, before this object existed); None when it is off
        self._status = status
        self._saw_data = False
        if presenter is not None:
            presenter.on_ready = self._push_presenter
        self.context = context
        self.belt = belt
        self.prompt = prompt
        self.request = request
        self.recursion_limit = max_rounds * 2 + 1
        self.max_rounds = max_rounds
        self.middleware = [
            AdaptiveTools(
                belt,
                runner,
                context,
                model=model,
                prompt=base_prompt,
                hygiene=services.hygiene,
                results=services.results_for(context) if services.data_refs else None,
                on_data=self._on_data if self._presenter_auto else None,
                on_activity=self._on_activity if self._status is not None else None,
            )
        ]
        self._wire = WireEmitter(context.session_id, context.run_id, design)
        self._options = WireOptions.from_metadata(context.session_metadata)
        self._tap = A2uiTap(design.catalog) if self._options.a2ui else None
        self._agui = (
            AguiEncoder(
                getattr(context, "thread_id", None) or context.session_id,
                context.run_id,
                artifacts={
                    a.artifact_id: a.to_event() for a in services.book_for(context).live
                },
            )
            if self._options.agui
            else None
        )
        self._tags = (
            CallTags(
                tenant=context.tenant_id or "",
                user=context.user_id or "",
                run=context.run_id or "",
                client=context.tenant_id or "",
                use_case=AGENT_USE_CASE,
            )
            if services.hygiene is not None  # attribution (off by default)
            else None
        )
        self._reason, self._answer, self._rounds = "done", "", 0
        self._messages: list = []
        # Last, so that a line the narrator already wrote (it starts before this object exists) is handed
        # to a turn that is fully built: it is stamped and encoded with this turn's own state.
        if status is not None and status_out is not None:
            status_out.connect(self._emit_status)

    def configure(self, config: dict) -> dict:
        """The run config with this turn's round budget and attribution tags."""
        config = {**config, "recursion_limit": self.recursion_limit}
        return tag_config(config, self._tags) if self._tags is not None else config

    # ----------------------------------------------------------------- around the stream

    async def start(self) -> list[RuntimeItem]:
        await self.belt.recorder.record(RunStarted("user", request=self.request[:2000]))
        trust = self.services.trust
        out: list[RuntimeItem] = []
        if self._options.resume and trust is not None:
            # an AG-UI client answered interrupts: the person on THIS request decides
            # through the trust layer's desk (never an id from the payload)
            for decision in await apply_resume(
                trust.approvals,
                self._options.resume,
                tenant=self.context.tenant_id or "",
                by=self.context.user_id or "",
            ):
                decision.update(
                    session_id=self.context.session_id,
                    run_id=self.context.run_id,
                    timestamp=int(time.time() * 1000),
                )
                out.append(decision)
                out += self._agui_events(decision)
        return out

    # ------------------------------------------------------------------ events beside the stream

    def attach(self, queue: Optional[asyncio.Queue]) -> None:
        """The runtime merges this queue into the turn's stream: from now on side events go there at once.
        ``None`` ends that (the stream is over): what comes after waits to be returned by ``finish``."""
        self._side = queue
        if queue is not None:
            waiting, self._waiting = self._waiting, []
            if waiting:
                queue.put_nowait(("side", waiting))

    def _put(self, items: list[RuntimeItem]) -> None:
        if not items:
            return
        if self._side is not None:
            self._side.put_nowait(("side", items))
        else:
            self._waiting += items

    def _push_presenter(self) -> None:
        self._put(self._from_presenter(self.presenter.drain()))

    def _emit_status(self, event: dict) -> None:
        self._put(self._from_presenter([event]))

    def _on_activity(self, kind: str, info: str) -> None:
        if self._status is None:
            return
        if kind == "data":
            self._saw_data = True
            self._status.gathered()
        elif kind == "call":
            self._status.changing()

    def _on_data(self, messages: list) -> None:
        """A data result was kept: the presenter looks at it beside the agent (and decides on a card)."""
        self.presenter.auto(PresentJob(intent="", conversation=messages))

    def _from_presenter(self, held: list) -> list[RuntimeItem]:
        """The presenter's events (its cards go down the same path as a card a tool returned)."""
        out: list[RuntimeItem] = []
        for event in held:
            if (
                self._status is not None
                and event.get("event_type") == BACKGROUND
                and event.get("state") == "started"
                and not event.get("auto")
            ):
                self._status.building()  # a card was asked for: say so (not when the presenter may decide on none)
            if event.get("event_type") == "tool_result":
                out += self._through(event)
            else:
                stamped = {
                    **event,
                    "timestamp": int(time.time() * 1000),
                    "session_id": self.context.session_id,
                    "run_id": self.context.run_id,
                }
                out.append(stamped)
                out += self._agui_events(stamped)
        return out

    def _through(self, item: dict) -> list[RuntimeItem]:
        out: list[RuntimeItem] = []
        for extra in self._wire.after(item):
            if self._tap is not None:
                extra = self._tap.annotate(extra)
            out.append(extra)
            out += self._agui_events(extra)
        return out

    def observe(self, item: RuntimeItem) -> list[RuntimeItem]:
        out: list[RuntimeItem] = []
        if (
            self._status is not None
            and self._saw_data
            and isinstance(item, dict)
            and item.get("event_type") == "content_delta"
        ):
            self._status.answering()  # the answer is on its way: stages already passed are not worth a line
        if self._agui is not None and isinstance(item, dict):
            out += [envelope(event) for event in self._agui.encode(item)]
        out += self._through(item)
        if self.presenter is not None:
            out += self._from_presenter(self.presenter.drain())
        return out

    async def finish(self, messages: list) -> list[RuntimeItem]:
        """The last events of a run that ended normally. ``messages`` are the
        conversation as dicts (``messages_to_dict``)."""
        self._messages = messages
        out_presented: list[RuntimeItem] = []
        if self.presenter is not None:
            # the answer is written; a card still being built is waited for (its own timeout)
            held = await self.presenter.wait()
            waiting, self._waiting = self._waiting, []
            out_presented = [*waiting, *self._from_presenter(held)]
        if self.services.learning:
            _, self._answer, self._rounds = turn_summary(messages)
        last = await self._catalog()
        out: list[RuntimeItem] = [
            *out_presented,
            last,
            *self._agui_events(last),
        ]
        if self._agui is not None:
            out += [envelope(event) for event in self._agui.finish()]
        return out

    def fail(self, error: BaseException) -> list[RuntimeItem]:
        self._reason = "error"
        if self._agui is None:
            return []
        message = str(error) or type(error).__name__
        return [envelope(event) for event in self._agui.finish(message)]

    async def close(self) -> None:
        if self._status is not None:
            self._status.cancel()
        if self.presenter is not None:
            self.presenter.cancel()
        learning = self.services.learning
        if self.services.catalog is not None and self._reason == "done":
            await self.services.catalog.record(
                self.context, self.request, self._messages
            )
        await self.belt.recorder.record(
            RunFinishedEvent(
                self._reason, answer=self._answer[:2000], rounds=self._rounds
            )
        )
        if learning is None:
            return
        await learning.checkpoint(self.belt.scope, self.belt.recorder)
        if learning.on_run_finished is not None:
            try:
                await learning.on_run_finished(
                    self.belt.scope, self.context.run_id or ""
                )
            except Exception:  # the learner never fails a turn
                pass

    # ---------------------------------------------------------------------------- helpers

    def _agui_events(self, item: dict) -> list[RuntimeItem]:
        if self._agui is None:
            return []
        return [envelope(event) for event in self._agui.encode(item)]

    async def _catalog(self) -> dict:
        """The tools the agent has now (``adaptive_catalog``); informational, so it
        never fails the turn."""
        rows = []
        try:
            snapshot = await self.belt.snapshot()
            for tool in snapshot.tools:
                version = getattr(tool, "version", None)
                if version is not None:  # created tools only
                    rows.append(
                        {
                            "name": version.name,
                            "description": version.summary,
                            "version": version.number,
                            "status": "active",
                        }
                    )
        except Exception:
            rows = []
        return catalog_event(rows, self.context.session_id, self.context.run_id)


async def skill_blocks(belt: Any, request: str) -> tuple[str, str]:
    """The frozen skill index and the per-request matches, or empty ones (skills
    never fail the turn)."""
    layer = belt.skill_layer
    if layer is None:
        return "", ""
    try:
        return await layer.core_block(), await layer.prefetch(request)
    except Exception:
        return "", ""


def prompt_section(
    design: DesignSystem, services: AdaptiveServices, core: str, tail: str
) -> str:
    """The text the add-on appends to the client's prompt."""
    from control_plane.agent.adaptive.prompt import DATA_REFS

    extra = DATA_REFS if services.data_refs else ""
    return section(
        design, effective_modes(design, services.ui_modes), core, tail, extra
    )


__all__ = ["AdaptiveTurn", "MAX_ROUNDS", "prompt_section", "skill_blocks"]
