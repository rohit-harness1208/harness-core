"""Stream events (``agent.streaming.StreamFormatter``).

Ported from the old ``HarnessAgent._classify_chunk`` / ``_format_stream_event``
tests (``tests/unit/libs/test_agent.py``); the formatter keeps the reasoning
block id between chunks as the agent did.
"""

from unittest.mock import MagicMock, patch

from control_plane.agent.streaming import StreamFormatter


class TestClassifyChunk:
    def _agent(self):
        return StreamFormatter(None)

    def test_tool_message(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "ToolMessage"
        event_type, key, complete = agent.classify(chunk)
        assert event_type == "tool_result"
        assert complete is True

    def test_human_message(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "HumanMessage"
        event_type, _, complete = agent.classify(chunk)
        assert event_type == "human_message"
        assert complete is True

    def test_ai_message_with_complete_tool_call(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = ""
        chunk.tool_calls = [{"name": "foo", "args": {"x": 1}, "id": "tc1"}]
        event_type, _, complete = agent.classify(chunk)
        assert event_type == "tool_call"
        assert complete is True

    def test_ai_message_with_incomplete_tool_call(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = ""
        chunk.tool_calls = [{"name": None, "args": None, "id": None}]
        event_type, _, _ = agent.classify(chunk)
        assert event_type is None

    def test_ai_message_string_content(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = "Hello!"
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "content_delta"
        assert key == "response_content"

    def test_ai_message_empty_string(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = ""
        chunk.tool_calls = []
        event_type, _, _ = agent.classify(chunk)
        assert event_type == "message_start"

    def test_ai_message_empty_list(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = []
        chunk.tool_calls = []
        event_type, _, _ = agent.classify(chunk)
        assert event_type == "message_start"

    def test_ai_message_reasoning_start(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "reasoning", "id": "r1", "summary": []}]
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "reasoning_start"
        assert key == "r1"

    def test_ai_message_reasoning_delta_with_summary(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [
            {"type": "reasoning", "id": "r1", "summary": [{"text": "thinking..."}]}
        ]
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "reasoning_delta"
        assert key == "r1"

    def test_ai_message_reasoning_delta_no_id_uses_stored(self):
        agent = self._agent()
        agent._current_reasoning_id = "stored-id"
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [
            {"type": "reasoning", "id": None, "summary": [{"text": "more thinking"}]}
        ]
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "reasoning_delta"
        assert key == "stored-id"

    def test_ai_message_function_call_complete(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "function_call", "name": "fn", "arguments": "{}"}]
        chunk.tool_calls = []
        event_type, _, complete = agent.classify(chunk)
        assert event_type == "tool_call"
        assert complete is True

    def test_ai_message_function_call_incomplete(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "function_call", "name": None, "arguments": None}]
        chunk.tool_calls = []
        event_type, _, _ = agent.classify(chunk)
        assert event_type is None

    def test_ai_message_text_in_list(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "text", "text": "hello"}]
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "content_delta"
        assert key == "response_content"

    def test_unknown_message_type(self):
        agent = self._agent()
        chunk = MagicMock()
        chunk.__class__.__name__ = "SomeOtherMessage"
        event_type, _, _ = agent.classify(chunk)
        assert event_type == "message_delta"


class TestFormatStreamEvent:
    def test_returns_none_for_skipped_events(self):
        agent = StreamFormatter("r1")
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "function_call", "name": None, "arguments": None}]
        chunk.tool_calls = []
        assert agent.format(chunk) is None

    @patch("control_plane.agent.streaming.messages_to_dict")
    def test_returns_structured_event(self, mock_m2d):
        mock_m2d.return_value = [{"data": {"id": "mid", "additional_kwargs": {}}}]
        agent = StreamFormatter("r1")
        chunk = MagicMock()
        chunk.__class__.__name__ = "HumanMessage"
        event = agent.format(chunk)
        assert event is not None
        assert event["event_type"] == "human_message"
        assert event["run_id"] == "r1"
        assert event["is_complete"] is True

    @patch("control_plane.agent.streaming.messages_to_dict")
    def test_accumulation_key_added(self, mock_m2d):
        mock_m2d.return_value = [{"data": {"id": "mid", "additional_kwargs": {}}}]
        agent = StreamFormatter("r1")
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = "text"
        chunk.tool_calls = []
        event = agent.format(chunk)
        assert event["accumulation_key"] == "response_content"


class TestClassifyChunkEdgeCases:
    def test_ai_message_list_content_non_dict_first_item(self):
        agent = StreamFormatter(None)
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = ["just a string"]
        chunk.tool_calls = []
        event_type, _, _ = agent.classify(chunk)
        assert event_type == "message_delta"

    def test_ai_message_chunk_subclass_name(self):
        agent = StreamFormatter(None)
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessageChunk"
        chunk.content = "partial text"
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "content_delta"
        assert key == "response_content"

    def test_reasoning_start_no_id(self):
        agent = StreamFormatter(None)
        chunk = MagicMock()
        chunk.__class__.__name__ = "AIMessage"
        chunk.content = [{"type": "reasoning", "id": None, "summary": []}]
        chunk.tool_calls = []
        event_type, key, _ = agent.classify(chunk)
        assert event_type == "reasoning_start"
        assert key is None

    def test_reasoning_delta_stores_and_reuses_id(self):
        agent = StreamFormatter(None)
        chunk1 = MagicMock()
        chunk1.__class__.__name__ = "AIMessage"
        chunk1.content = [
            {"type": "reasoning", "id": "r-new", "summary": [{"text": "..."}]}
        ]
        chunk1.tool_calls = []
        agent.classify(chunk1)
        assert agent._current_reasoning_id == "r-new"

        chunk2 = MagicMock()
        chunk2.__class__.__name__ = "AIMessage"
        chunk2.content = [
            {"type": "reasoning", "id": None, "summary": [{"text": "more"}]}
        ]
        chunk2.tool_calls = []
        _, key, _ = agent.classify(chunk2)
        assert key == "r-new"


class TestFormatStreamEventEdgeCases:
    @patch("control_plane.agent.streaming.messages_to_dict")
    def test_event_without_data_key(self, mock_m2d):
        mock_m2d.return_value = [{"no_data_key": True}]
        agent = StreamFormatter("r1")
        chunk = MagicMock()
        chunk.__class__.__name__ = "HumanMessage"
        event = agent.format(chunk)
        assert event is not None
        assert event["event_type"] == "human_message"

    @patch("control_plane.agent.streaming.messages_to_dict")
    def test_event_updates_additional_kwargs_with_ids(self, mock_m2d):
        mock_m2d.return_value = [
            {"data": {"id": "mid-99", "additional_kwargs": {"existing": True}}}
        ]
        agent = StreamFormatter("r1")
        chunk = MagicMock()
        chunk.__class__.__name__ = "ToolMessage"
        event = agent.format(chunk)
        msg_data = event["message"]["data"]["additional_kwargs"]
        assert msg_data["message_id"] == "mid-99"
        assert msg_data["run_id"] == "r1"
        assert msg_data["existing"] is True
