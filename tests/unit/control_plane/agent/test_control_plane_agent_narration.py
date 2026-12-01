"""The narrator tells the speaker, as plain facts, what a long-running agent is doing."""

import asyncio

import pytest

from control_plane.agent.narration import Narrator, humanize, tool_fact


def call(tool, **args):
    return {
        "event_type": "tool_call",
        "message": {"data": {"tool_calls": [{"name": tool, "args": args}]}},
    }


TEXT = {"event_type": "content_delta", "message": {"data": {"content": "hi"}}}


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make(**kw):
    said = []

    async def say(text):
        said.append(text)

    clock = Clock()
    return Narrator(say, clock=clock, **kw), said, clock


def test_a_tool_call_becomes_a_plain_fact():
    assert tool_fact(call("query_data")) == "the assistant is using query data"
    assert (
        tool_fact(call("tool", op="create", name="show_app"))
        == "the assistant is using tool (create show app)"
    )
    assert tool_fact({"event_type": "tool_call"}) == ""
    assert humanize("a_b-c.d") == "a b c d"


@pytest.mark.asyncio
async def test_nothing_is_said_while_the_work_is_quick():
    narrator, said, clock = make(delay_s=5)
    clock.now += 2
    await narrator.observe(call("query_data"))
    assert said == []


@pytest.mark.asyncio
async def test_a_long_run_gets_a_note_that_forbids_promising_it_is_nearly_done():
    narrator, said, clock = make(delay_s=5)
    clock.now += 7
    await narrator.observe(call("query_data"))
    assert len(said) == 1
    assert "the assistant is using query data" in said[0]
    assert "almost done" in said[0]  # the instruction not to imply it


@pytest.mark.asyncio
async def test_notes_are_spaced_and_capped():
    narrator, said, clock = make(delay_s=0, min_gap_s=6, max_notes=2)
    clock.now += 7
    for i in range(5):
        await narrator.observe(call(f"step_{i}"))
        clock.now += 2 if i == 0 else 7
    assert len(said) == 2 and "step 0" in said[0] and "step 2" in said[1]


@pytest.mark.asyncio
async def test_other_events_are_ignored():
    narrator, said, clock = make(delay_s=0)
    clock.now += 10
    await narrator.observe(TEXT)
    assert said == []


@pytest.mark.asyncio
async def test_a_quiet_agent_gets_a_plain_still_working_note():
    said = []

    async def say(text):
        said.append(text)

    narrator = Narrator(say, quiet_s=0.05, max_notes=2)
    narrator.start()
    await asyncio.sleep(0.2)
    await narrator.stop()
    assert 1 <= len(said) <= 2 and "still working" in said[0]


@pytest.mark.asyncio
async def test_a_failing_speaker_never_fails_the_turn():
    async def say(text):
        raise RuntimeError("socket closed")

    clock = Clock()
    narrator = Narrator(say, delay_s=0, clock=clock)
    clock.now += 10
    await narrator.observe(call("query_data"))


@pytest.mark.asyncio
async def test_no_speaker_is_a_no_op():
    narrator = Narrator(None)
    narrator.start()
    await narrator.observe(call("query_data"))
    await narrator.stop()
    assert narrator.sent == 0
