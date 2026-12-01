"""The status line: written for this request, shown at the moment its stage happens, never stale, never failing a turn."""

import asyncio
from types import SimpleNamespace

import pytest

from control_plane.agent.adaptive.status import (
    FIRST_SYSTEM,
    PLAN_SYSTEM,
    RULES,
    STATUS,
    StatusNarrator,
    StatusOut,
    build,
    conversation_so_far,
)

PLAN = {
    "gathering": "Pulling the payer coverage",
    "changing": "Logging the call",
    "building": "Putting the ranking together",
}


class Writer:
    """A scripted model: ``first`` answers the first-line call, ``plan`` the plan call (each may be a value,
    an Exception, or ``(delay, value)``)."""

    def __init__(self, first="Checking payer access for Yeztugo", plan=PLAN):
        self.first, self.plan, self.calls = first, plan, []

    async def json(self, **kw):
        self.calls.append(kw)
        is_plan = "gathering" in kw["schema"]["properties"]
        reply = self.plan if is_plan else self.first
        if isinstance(reply, tuple):
            await asyncio.sleep(reply[0])
            reply = reply[1]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(data=reply if is_plan else {"line": reply})


def _narrator(model, **kw):
    seen = []
    kw.setdefault("min_gap_s", 0.0)
    return StatusNarrator(model, seen.append, **kw), seen


async def _settle(n=0.05):
    await asyncio.sleep(n)


@pytest.mark.asyncio
async def test_the_first_line_comes_from_the_request_and_is_an_event_the_screen_renders():
    model = Writer()
    n, seen = _narrator(model)
    n.begin("Which payers block Yeztugo?", "User: hi\nAssistant: hello")
    await _settle()
    assert seen == [
        {
            "event_type": STATUS,
            "stage": "understanding",
            "text": "Checking payer access for Yeztugo",
            "seq": 1,
        }
    ]
    assert (
        len(model.calls) == 2
    )  # the first line, and the plan for the stages to come, in parallel
    assert {c["system"] for c in model.calls} == {FIRST_SYSTEM, PLAN_SYSTEM}
    for c in model.calls:
        assert (
            "Which payers block Yeztugo?" in c["user"]
            and "Earlier in this conversation" in c["user"]
        )
        assert c["max_output_tokens"] <= 200  # lines, not an essay


def test_the_rules_keep_internal_words_off_the_screen():
    for banned in ("tools", "queries", "SQL", "models", "assistant"):
        assert banned in RULES  # named so the model is told not to say them
    assert "Never mention how the work is done" in RULES
    assert "Do not state results" in RULES
    assert RULES in FIRST_SYSTEM and RULES in PLAN_SYSTEM


@pytest.mark.asyncio
async def test_a_stage_shows_the_line_written_in_advance_with_no_model_call():
    model = Writer()
    n, seen = _narrator(model)
    n.begin("Which payers block Yeztugo?")
    await _settle()
    calls = len(model.calls)
    n.gathered()
    await _settle()
    assert [(e["stage"], e["text"]) for e in seen] == [
        ("understanding", "Checking payer access for Yeztugo"),
        ("gathering", "Pulling the payer coverage"),
    ]
    assert (
        len(model.calls) == calls
    )  # nothing was asked of a model when the stage happened
    assert [e["seq"] for e in seen] == [1, 2]


@pytest.mark.asyncio
async def test_a_stage_that_arrives_before_the_plan_waits_for_it_a_slow_first_line_is_dropped():
    model = Writer(first=(0.2, "Reading your request"), plan=(0.05, PLAN))
    n, seen = _narrator(model)
    n.begin("Which payers block Yeztugo?")
    await _settle(0.01)
    n.gathered()  # the plan is not written yet
    await asyncio.sleep(0.35)
    # the plan came first, so the later-stage line is shown and the slow first line never replaces it
    assert [e["text"] for e in seen] == ["Pulling the payer coverage"]


@pytest.mark.asyncio
async def test_lines_are_spaced_so_the_screen_does_not_flicker():
    model = Writer()
    seen = []
    n = StatusNarrator(model, seen.append, min_gap_s=0.15)
    n.begin("Show my tasks")
    await _settle(0.02)
    n.gathered()
    await asyncio.sleep(0.4)
    assert len(seen) == 2 and [e["seq"] for e in seen] == [1, 2]


@pytest.mark.asyncio
async def test_once_the_answer_is_on_its_way_a_lookup_is_not_worth_a_line_but_a_requested_view_is():
    n, seen = _narrator(Writer())
    n.begin("Rank my accounts")
    await _settle()
    n.answering()
    n.gathered()
    n.building()
    await _settle()
    assert [e["stage"] for e in seen] == ["understanding", "building"]


@pytest.mark.asyncio
async def test_a_stage_that_has_passed_is_never_shown_again_and_a_repeat_is_not_shown_twice():
    n, seen = _narrator(Writer())
    n.begin("Log a call")
    await _settle()
    n.changing()
    await _settle()
    n.gathered()  # a lookup after the change: an earlier stage than the one on screen
    n.changing()  # the same line again
    await _settle()
    assert [e["stage"] for e in seen] == ["understanding", "changing"]


@pytest.mark.asyncio
async def test_a_line_that_cannot_be_written_is_simply_not_shown():
    n, seen = _narrator(
        Writer(first=RuntimeError("model down"), plan=RuntimeError("model down"))
    )
    n.begin("Anything")
    await _settle()
    n.gathered()
    await _settle()
    assert seen == []
    slow, seen = _narrator(
        Writer(first=(5, "too late"), plan=(5, PLAN)), timeout_s=0.05
    )
    slow.begin("Anything")
    await asyncio.sleep(0.15)
    assert seen == []
    empty, seen = _narrator(
        Writer(first="   ", plan={"gathering": "", "changing": "", "building": ""})
    )
    empty.begin("Anything")
    empty.gathered()
    await _settle()
    assert seen == []


@pytest.mark.asyncio
async def test_a_request_with_no_words_writes_nothing_and_cancel_stops_the_rest():
    model = Writer()
    n, seen = _narrator(model)
    n.begin("   ")
    n.gathered()
    await _settle()
    assert model.calls == [] and seen == []
    slow, seen = _narrator(Writer(first=(1, "never"), plan=(1, PLAN)))
    slow.begin("Anything")
    slow.cancel()
    await _settle()
    assert seen == []


def test_the_events_wait_for_the_turn_to_connect_then_go_through_in_order():
    out = StatusOut()
    out.emit({"n": 1})
    out.emit({"n": 2})
    got = []
    out.connect(got.append)
    out.emit({"n": 3})
    assert got == [{"n": 1}, {"n": 2}, {"n": 3}]


def test_the_conversation_so_far_is_the_last_exchanges_without_the_new_request():
    msgs = [
        SimpleNamespace(type="human", content="Who is Isla Costa?"),
        SimpleNamespace(
            type="ai", content=[{"type": "text", "text": "A top prescriber."}]
        ),
        SimpleNamespace(type="tool", content="ignored"),
        SimpleNamespace(type="human", content="And her last call?"),
    ]
    assert (
        conversation_so_far(msgs)
        == "User: Who is Isla Costa?\nAssistant: A top prescriber."
    )
    assert conversation_so_far(msgs[-1:]) == ""
    assert isinstance(build(Writer(), lambda e: None), StatusNarrator)


# ---------- the turn's side channel and the harness hooks that feed the narrator ----------


def _turn():
    from control_plane.agent.adaptive.turn import AdaptiveTurn

    t = object.__new__(AdaptiveTurn)
    t._side, t._waiting, t._status, t._saw_data = None, [], None, False
    t._agui, t._tap = None, None
    t._wire = SimpleNamespace(after=lambda e: [])
    t.context = SimpleNamespace(session_id="s1", run_id="r1")
    t.presenter = None
    return t


def test_side_events_wait_until_the_stream_is_attached_then_go_straight_to_it():
    t = _turn()
    t._emit_status(
        {"event_type": STATUS, "text": "Early line", "stage": "understanding", "seq": 1}
    )
    assert len(t._waiting) == 1  # nobody to give it to yet
    q = asyncio.Queue()
    t.attach(q)
    kind, items = q.get_nowait()
    assert kind == "side" and items[0]["text"] == "Early line"
    assert (
        items[0]["session_id"] == "s1" and items[0]["run_id"] == "r1"
    )  # stamped for the stream
    t._emit_status(
        {"event_type": STATUS, "text": "Next", "stage": "gathering", "seq": 2}
    )
    assert q.get_nowait()[1][0]["text"] == "Next"  # now immediate
    t.attach(None)  # the stream is over: later events wait for ``finish``
    t._emit_status(
        {"event_type": STATUS, "text": "After", "stage": "building", "seq": 3}
    )
    assert q.empty() and t._waiting[0]["text"] == "After"


@pytest.mark.asyncio
async def test_the_turn_tells_its_narrator_what_is_happening():
    from control_plane.agent.adaptive.presenter import BACKGROUND

    said = []

    class Narrator:
        def gathered(self):
            said.append(("gathered",))

        def changing(self):
            said.append(("changing",))

        def building(self):
            said.append(("building",))

        def answering(self):
            said.append(("answering",))

    t = _turn()
    t._status = Narrator()
    t._on_activity("data", "10 rows, fields hcp, trx")
    t._on_activity("call", "change data")
    # a card the harness started on its own is not announced (the presenter may decide there is none)
    t._from_presenter(
        [{"event_type": BACKGROUND, "state": "started", "what": "card", "auto": True}]
    )
    t._from_presenter(
        [{"event_type": BACKGROUND, "state": "started", "what": "card", "auto": False}]
    )
    t.observe({"event_type": "content_delta", "message": {"data": {"content": "x"}}})
    assert said == [("gathered",), ("changing",), ("building",), ("answering",)]
    assert t._saw_data


@pytest.mark.asyncio
async def test_the_middleware_reports_calls_that_may_change_things_and_what_came_back():
    from langchain_core.messages import ToolMessage

    from control_plane.agent.adaptive.middleware import AdaptiveTools
    from control_plane.agent.adaptive.ui.results import ResultBook

    rows = '{"columns": ["payer", "status"], "rows": [["Aetna", "blocked"]]}'

    class Runner:
        async def run_calls(self, calls, messages, context, tools, **kw):
            return [ToolMessage(content=rows, tool_call_id=calls[0]["id"])]

    heard = []
    mw = object.__new__(AdaptiveTools)
    mw.results, mw.runner = ResultBook(), Runner()
    mw.context = SimpleNamespace(run_id="r", timer=None)
    mw.on_activity = lambda kind, info: heard.append((kind, info))
    tools = {
        "query_data": SimpleNamespace(name="query_data", version=None, read_only=True),
        "change_data": SimpleNamespace(
            name="change_data", version=None, read_only=False
        ),
        "tool": SimpleNamespace(name="tool", version=None),
    }

    async def current():
        return tools

    mw._current = current

    async def call(name):
        request = SimpleNamespace(
            tool_call={"name": name, "id": "c", "args": {}},
            tool=None,
            state={"messages": []},
        )
        await mw.awrap_tool_call(request, None)

    await call("query_data")
    assert heard == [
        ("data", "1 rows, fields payer, status")
    ]  # a shape, no tool name, no values
    heard.clear()
    await call("change_data")
    assert heard[0] == (
        "call",
        "change data",
    )  # a tool that may change something is announced first
    assert heard[1][0] == "data"
    heard.clear()
    await call("tool")  # the agent's own bookkeeping says nothing
    assert heard == []


def test_a_model_reply_with_something_after_the_json_is_still_read():
    from control_plane.agent.adaptive.learning.gateway_model import first_json_object

    plan = '{"gathering": "Pulling the payer coverage", "changing": "", "building": ""}'
    assert first_json_object(plan)["gathering"] == "Pulling the payer coverage"
    assert first_json_object(plan + "\n}") == first_json_object(
        plan
    )  # a stray closing brace
    assert first_json_object("  " + plan + "\n" + plan) == first_json_object(
        plan
    )  # the object twice
    with pytest.raises(ValueError):
        first_json_object("not json at all")


@pytest.mark.asyncio
async def test_an_empty_reply_from_the_small_model_is_asked_for_again_once():
    class Flaky(Writer):
        def __init__(self):
            super().__init__()
            self.n = 0

        async def json(self, **kw):
            if "gathering" not in kw["schema"]["properties"]:
                self.n += 1
                if self.n == 1:
                    raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return await super().json(**kw)

    model = Flaky()
    n, seen = _narrator(model)
    n.begin("Which payers block Yeztugo?")
    await _settle(0.1)
    assert [e["text"] for e in seen] == ["Checking payer access for Yeztugo"]
    assert model.n == 2  # once more, and then it worked
