"""Voice tool calls (``agent.tools.voice.VoiceToolRunner``): the client's
``ToolProvider`` resolves the slug and the tool, the tool's voice arguments are
shaped and its voice needs filled from the VAPI metadata (what each client's
``build_tool_args`` did), then the VAPI response is built as before."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from control_plane.agent.tools import registry
from control_plane.agent.tools.base import Need
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.agent.tools.voice import VoiceToolRunner


def _request(arguments, metadata):
    return {
        "message": {
            "toolCallList": [
                {"id": "tc-1", "function": {"name": "x", "arguments": arguments}}
            ],
            "assistant": {"metadata": metadata},
        }
    }


@pytest.fixture
def provider(monkeypatch):
    lc_tool = MagicMock()
    lc_tool.name = "query_territory"
    lc_tool.ainvoke = AsyncMock(
        return_value={"context": "3 sites", "extra_kwargs": {"map_card": {"m": 1}}}
    )
    tool = LangChainTool(
        lc_tool,
        voice_needs={
            "user_id": Need.SELECTED_REP,
            "latitude": Need.LATITUDE,
            "longitude": Need.LONGITUDE,
        },
        voice_arguments=lambda args, md: {"intent": args.get("intent"), "limit": 10},
    )
    provider = MagicMock()
    provider.tool_name.side_effect = {"query-territory": "query_territory"}.get
    provider.tool_by_name.return_value = tool
    monkeypatch.setattr(registry, "tool_provider", lambda tenant: provider)
    monkeypatch.setattr(registry, "enabled_builtins", dict)
    return lc_tool


@pytest.mark.asyncio
async def test_invoke_fills_the_voice_needs_and_answers_vapi(provider):
    response = await VoiceToolRunner().invoke(
        "clienta",
        "query-territory",
        _request(
            '{"intent": "overdue", "extra": 1}',
            {"tamUserId": "rep@x.com", "lat": "37.5", "lng": "-122", "sessionId": "s"},
        ),
    )
    args, kwargs = provider.ainvoke.call_args
    assert args[0] == {
        "intent": "overdue",
        "limit": 10,
        "user_id": "rep@x.com",
        "latitude": 37.5,
        "longitude": -122.0,
    }
    assert "config" in kwargs
    assert response["results"] == [
        {
            "toolCallId": "tc-1",
            "result": "3 sites",
            "metadata": {"toolCalls": [{"map_card": {"m": 1}}]},
        }
    ]
    assert response["publish"][0]["payload"] == {
        "type": "map_card",
        "content": {"m": 1},
    }


def test_the_slug_maps_through_the_provider(provider):
    assert (
        VoiceToolRunner.tool_id_to_name("clienta", "query-territory") == "query_territory"
    )
    assert VoiceToolRunner.tool_id_to_name("clienta", "nope") is None


@pytest.mark.asyncio
async def test_unknown_slug_raises_value_error(provider):
    with pytest.raises(ValueError, match="Unknown tool_id"):
        await VoiceToolRunner().invoke("clienta", "nope", _request("{}", {}))
