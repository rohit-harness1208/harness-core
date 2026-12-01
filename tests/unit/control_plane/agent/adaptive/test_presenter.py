"""The sidecar presenter: a card built beside the answer, through the same UI checks."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.presenter import (
    BACKGROUND,
    PRESENT,
    Presenter,
    PresenterHub,
    PresentJob,
    PresentTool,
    build,
    conversation_text,
    data_text,
    on_screen,
)
from control_plane.agent.adaptive.ui.pipeline import UiPipeline
from control_plane.agent.adaptive.ui.results import ResultBook

ROWS = json.dumps(
    {"columns": ["payer", "status"], "rows": [["Aetna", "blocked"], ["Cigna", "pa"]]}
)


class Model:
    """A scripted presenter model: returns the cards given, in order."""

    def __init__(self, *cards, delay=0.0):
        self.cards, self.calls, self.delay = list(cards), [], delay

    async def json(self, **kw):
        self.calls.append(kw)
        await asyncio.sleep(self.delay)
        card = self.cards.pop(0)
        if isinstance(card, Exception):
            raise card
        return SimpleNamespace(data=card)


GOOD = {
    "kind": "react",
    "source": "import {Card, Table} from '@design-system'; "
    "export default function App(){ return <Card title='Payers'><Table columns={['Payer','Status']} "
    "rows={DATA.rows.map(r => [r.payer, r.status])}/></Card>; }",
    "artifact_id": "",
    "data": [{"name": "rows", "handle": "r1"}],
    "summary": "A table of two payers and their status; Aetna is blocked.",
}


def _world(model):
    results = ResultBook()
    assert results.add("query_data", ROWS) == "r1"
    design = DesignSystem.from_metadata(
        {
            "design_system": {
                "name": "t",
                "tokens": {"surface": "#fff"},
                "components": [
                    {"name": "Card", "props": ["title"]},
                    {"name": "Table", "props": ["columns", "rows"]},
                ],
                "ui_modes": ["react"],
            }
        }
    )
    ui = UiPipeline(design=design, modes=("react",), results=results)
    return Presenter(model, ui, design, results, kinds=("react",)), ui, results


@pytest.mark.asyncio
async def test_a_card_is_built_from_the_results_and_goes_through_the_checks():
    model = Model(GOOD)
    presenter, ui, _ = _world(model)
    presented = await presenter.present(PresentJob(intent="payers by restriction"))
    assert presented is not None and presented.artifact_id.startswith("card_")
    assert [a.artifact_id for a in ui.book.live] == [presented.artifact_id]
    # what the card shows is kept for the agent's next turn and the voice
    assert ui.book.notes[presented.artifact_id].startswith("A table of two payers")
    assert "Aetna is blocked" in on_screen(ui.book)
    prompt = model.calls[0]
    # everything the agent saw reaches the presenter, in full
    assert "Aetna" in prompt["user"] and "Cigna" in prompt["user"]
    assert "payers by restriction" in prompt["user"]
    assert prompt["max_output_tokens"] >= 16000


@pytest.mark.asyncio
async def test_a_refused_card_is_repaired_with_the_reasons_then_given_up_on():
    bad = {
        **GOOD,
        "source": "export default function App(){ return <div style={{color:'#ff0000'}}>x</div>; }",
    }
    model = Model(bad, GOOD)
    presenter, _, _ = _world(model)
    assert await presenter.present(PresentJob(intent="x")) is not None
    assert "was refused" in model.calls[1]["user"]  # the reasons went back to the model

    model = Model(bad, bad, bad)
    presenter, _, _ = _world(model)
    assert await presenter.present(PresentJob(intent="x")) is None
    assert len(model.calls) == 3  # one try and two repairs


@pytest.mark.asyncio
async def test_the_update_of_a_card_on_screen_keeps_its_id():
    model = Model(
        GOOD, {**GOOD, "artifact_id": "payers"}, {**GOOD, "artifact_id": "payers"}
    )
    presenter, ui, _ = _world(model)
    first = (
        await presenter.present(PresentJob(intent="x", artifact_id="payers"))
        .__await__()
        .__next__()
        if False
        else await presenter.present(PresentJob(intent="x", artifact_id="payers"))
    )
    assert first.artifact_id == "payers"
    again = await presenter.present(PresentJob(intent="more", artifact_id="payers"))
    assert (
        again.artifact_id == "payers"
        and again.artifact.version == first.artifact.version + 1
    )
    assert len(ui.book.live) == 1


@pytest.mark.asyncio
async def test_the_present_tool_returns_at_once_and_the_card_arrives_by_itself():
    presenter, _, _ = _world(Model(GOOD, delay=0.2))
    hub = PresenterHub(presenter)
    tool = PresentTool(hub)
    assert tool.name == PRESENT and tool.read_only
    result = await tool.run({"intent": "payers", "conversation": {"messages": []}})
    assert "appear by itself" in result["context"]
    assert hub.pending
    first = hub.drain()
    assert [e["state"] for e in first] == ["started"] and first[0][
        "event_type"
    ] == BACKGROUND

    events = await hub.wait()
    kinds = [e["event_type"] for e in events]
    assert kinds == ["tool_result", BACKGROUND]
    card = events[0]["message"]["data"]["additional_kwargs"]["ui_artifact"]
    assert card["kind"] == "react" and card["artifact_id"]
    assert events[1]["state"] == "done"
    # the end of the work says which card it is and what it shows (the voice is told this)
    assert events[1]["artifact_id"] == card["artifact_id"]
    assert "Aetna" in events[1]["summary"]


@pytest.mark.asyncio
async def test_a_failing_or_slow_presenter_never_fails_the_turn():
    presenter, _, _ = _world(Model(RuntimeError("model down")))
    hub = PresenterHub(presenter)
    hub.start(PresentJob(intent="x"))
    events = await hub.wait()
    assert [e["event_type"] for e in events] == [
        BACKGROUND,
        BACKGROUND,
    ]  # started, done: no card

    slow, _, _ = _world(Model(GOOD, delay=5))
    hub = PresenterHub(slow, timeout_s=0.1)
    hub.start(PresentJob(intent="x"))
    events = await hub.wait()
    assert all(e["event_type"] == BACKGROUND for e in events)


@pytest.mark.asyncio
async def test_a_turn_has_a_limit_of_cards_and_a_cancelled_turn_stops_the_work():
    presenter, _, _ = _world(Model(GOOD, GOOD, GOOD, GOOD, delay=0.2))
    hub = PresenterHub(presenter, max_jobs=2)
    assert hub.start(PresentJob(intent="a")) and hub.start(PresentJob(intent="b"))
    assert not hub.start(PresentJob(intent="c"))
    tool = PresentTool(hub)
    result = await tool.run({"intent": "d", "conversation": {"messages": []}})
    assert "No more cards" in result["context"]
    hub.cancel()
    await asyncio.sleep(0.05)
    assert not hub.pending


def test_the_presenter_sees_the_whole_conversation_and_every_result_in_full():
    results = ResultBook()
    results.add("query_data", ROWS)
    long_text = "x" * 20000
    messages = [
        {"type": "human", "data": {"content": f"Which payers block it? {long_text}"}},
        {
            "type": "ai",
            "data": {
                "content": "Checking.",
                "tool_calls": [
                    {
                        "name": "query_data",
                        "args": {"sql": "select payer from payer_access"},
                    },
                    {"name": "present", "args": {"intent": "ignored"}},
                ],
            },
        },
        {
            "type": "tool",
            "name": "query_data",
            "data": {"content": ROWS + "\n[result r1 from query_data: 2 rows]"},
        },
        {"type": "tool", "name": "other", "data": {"content": "plain tool output"}},
    ]
    text = conversation_text(messages, results)
    assert long_text in text  # nothing cut
    assert (
        "[query_data returned data: [result r1" in text
    )  # data is named, given whole below
    assert "plain tool output" in text
    # the presenter sees which query the answer rests on, so card and answer use the same data
    assert (
        "[Assistant ran query_data with" in text
        and "select payer from payer_access" in text
    )
    assert (
        "ignored" not in text
    )  # the request for the card itself is not part of its subject
    assert "Aetna" in data_text(results)


def test_build_gives_the_agent_one_tool_and_the_hub():
    setup = build(
        Model(), SimpleNamespace(book=SimpleNamespace(live=[])), None, ResultBook()
    )
    assert setup.tool.name == PRESENT and setup.hub is setup.tool.hub
    assert (
        "do not write card code yourself" in setup.prompt.lower()
        or "Do not write card code" in setup.prompt
    )


@pytest.mark.asyncio
async def test_present_runs_through_the_harness_tool_runner_with_the_conversation_filled_in():
    from langchain_core.messages import HumanMessage

    from control_plane.agent.tools.runner import ToolRunner

    presenter, _, _ = _world(Model(GOOD))
    hub = PresenterHub(presenter)
    tool = PresentTool(hub)
    context = SimpleNamespace(
        user_id="u",
        provider_user_id="p",
        tenant_id="t",
        persona=None,
        user_email=None,
        source=None,
        session_metadata={},
        run_id="run-1",
        document_sources=(),
    )
    call = {"name": PRESENT, "id": "c1", "args": {"intent": "payers by restriction"}}
    [message] = await ToolRunner().run_calls(
        [call],
        [HumanMessage(content="Which payers block it?")],
        context,
        {PRESENT: tool},
    )
    assert "appear by itself" in message.content
    assert hub.pending
    await hub.wait()


def test_the_presenter_is_taught_the_rules_the_checker_enforces():
    from control_plane.agent.adaptive.presenter import card_rules
    from control_plane.agent.adaptive.ui.react_check import (
        FORBIDDEN_BARE,
        FORBIDDEN_IDS,
    )

    rules = card_rules()
    for name in FORBIDDEN_BARE | set(FORBIDDEN_IDS):
        assert name in rules  # nothing the checker refuses is left out
    assert "lowercase letters, digits and underscores" in rules
    presenter, _, _ = _world(Model())
    assert rules in presenter.system()


# ---------- the harness starts the presenter (presenter_start: auto) ----------


@pytest.mark.asyncio
async def test_the_presenter_may_decide_that_nothing_is_worth_showing():
    model = Model({**GOOD, "kind": "none", "source": "", "data": [], "summary": ""})
    presenter, ui, _ = _world(model)
    assert await presenter.present(PresentJob(intent="")) is None
    assert len(model.calls) == 1 and not ui.book.live  # no repair loop, no card
    assert "Nobody asked for a card" in model.calls[0]["user"]


@pytest.mark.asyncio
async def test_the_newest_data_wins_and_a_card_already_shown_is_updated_not_copied():
    presenter, ui, _ = _world(
        Model(GOOD, GOOD, {**GOOD, "artifact_id": "x"}, delay=0.05)
    )
    hub = PresenterHub(presenter)
    hub.auto(PresentJob(intent=""))  # data one
    hub.auto(PresentJob(intent=""))  # newer data: the first, still running, is dropped
    events = await hub.wait()
    cards = [e for e in events if e["event_type"] == "tool_result"]
    assert len(cards) == 1  # only the newest job showed a card
    first = cards[0]["message"]["data"]["additional_kwargs"]["ui_artifact"][
        "artifact_id"
    ]
    model = presenter.model
    hub.auto(
        PresentJob(intent="")
    )  # later data in the same turn: updates that card in place
    await hub.wait()
    assert f"Update the card with id {first}" in model.calls[-1]["user"]


@pytest.mark.asyncio
async def test_the_auto_jobs_of_a_turn_are_limited():
    presenter, _, _ = _world(Model(*[GOOD] * 10, delay=0.01))
    hub = PresenterHub(presenter, max_auto=2)
    assert hub.auto(PresentJob(intent="")) and hub.auto(PresentJob(intent=""))
    assert not hub.auto(PresentJob(intent=""))
    await hub.wait()


def test_in_auto_mode_the_agent_gets_no_tool_for_cards_and_is_told_they_come_by_themselves():
    from control_plane.agent.adaptive.presenter import AUTO_GUIDE, GUIDE

    on = build(
        Model(),
        SimpleNamespace(book=SimpleNamespace(live=[])),
        None,
        ResultBook(),
        auto=True,
    )
    assert on.auto and on.tool is None and on.prompt == AUTO_GUIDE
    assert (
        "do not write card code" in AUTO_GUIDE.lower()
        or "you do not write card code" in AUTO_GUIDE
    )
    off = build(
        Model(), SimpleNamespace(book=SimpleNamespace(live=[])), None, ResultBook()
    )
    assert not off.auto and off.tool is not None and off.prompt == GUIDE


@pytest.mark.asyncio
async def test_a_kept_data_result_tells_the_turn_so_the_presenter_can_start():
    from langchain_core.messages import ToolMessage

    from control_plane.agent.adaptive.middleware import AdaptiveTools

    class Runner:
        async def run_calls(self, calls, messages, context, tools, **kw):
            return [ToolMessage(content=ROWS, tool_call_id=calls[0]["id"])]

    seen = []
    mw = object.__new__(AdaptiveTools)
    mw.results = ResultBook()
    mw.runner = Runner()
    mw.context = SimpleNamespace(run_id="r", timer=None)
    mw.on_data = lambda messages: seen.append(messages)
    tools = {
        "query_data": SimpleNamespace(name="query_data", version=None),
        "tool": SimpleNamespace(name="tool", version=None),
    }

    async def current():
        return tools

    mw._current = current

    async def call(name):
        request = SimpleNamespace(
            tool_call={"name": name, "id": "c", "args": {}},
            tool=None,
            state={"messages": ["m1"]},
        )
        return await mw.awrap_tool_call(request, None)

    await call("query_data")
    assert len(seen) == 1 and seen[0][0] == "m1" and "Aetna" in str(seen[0][-1].content)
    await call("tool")  # the agent's own bookkeeping is not data
    assert len(seen) == 1
