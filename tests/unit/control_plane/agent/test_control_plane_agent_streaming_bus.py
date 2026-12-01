"""Copied from ``tests/unit/libs/test_streaming_bus.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

import sys
from pathlib import Path

src_path = Path(__file__).parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from control_plane.agent.session.redis_stream import (
    RedisStreamingBus,
)

MODULE = "control_plane.agent.session.redis_stream"


def _make_redis_mock():
    """Create a mock Redis client with common async methods."""
    r = AsyncMock()
    r.hset = AsyncMock()
    r.hgetall = AsyncMock(return_value={})
    r.hget = AsyncMock(return_value=None)
    r.hdel = AsyncMock()
    r.expire = AsyncMock()
    r.delete = AsyncMock()
    r.lpush = AsyncMock()
    r.llen = AsyncMock(return_value=0)
    r.lrange = AsyncMock(return_value=[])
    r.rpush = AsyncMock()
    r.publish = AsyncMock()
    r.close = AsyncMock()

    pubsub = AsyncMock()
    pubsub.subscribe = AsyncMock()
    pubsub.unsubscribe = AsyncMock()
    pubsub.close = AsyncMock()

    async def _empty_listen():
        return
        yield  # make it an async generator that yields nothing

    pubsub.listen = _empty_listen
    r.pubsub.return_value = pubsub
    return r


@pytest.fixture
def redis_mock():
    return _make_redis_mock()


@pytest.fixture
def bus():
    b = RedisStreamingBus(buffer_size=50)
    return b


@pytest.fixture
def bus_with_redis(bus, redis_mock):
    """Bus pre-wired with mock redis connections."""
    bus._redis = redis_mock
    bus._pubsub_redis = redis_mock
    return bus


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------


class TestInit:
    def test_defaults(self):
        bus = RedisStreamingBus()
        assert bus._buffer_size == 50
        assert bus._subscribers == {}
        assert bus._pubsub_tasks == {}
        assert bus._closed is False
        assert bus._redis is None
        assert bus._pubsub_redis is None

    def test_custom_buffer_size(self):
        bus = RedisStreamingBus(buffer_size=100)
        assert bus._buffer_size == 100

    def test_redis_url_from_env(self):
        with patch.dict("os.environ", {"REDIS_URL": "redis://custom:1234"}):
            bus = RedisStreamingBus()
            assert bus._redis_url == "redis://custom:1234"


# ---------------------------------------------------------------------------
# _get_redis / _get_pubsub_redis
# ---------------------------------------------------------------------------


class TestGetRedis:
    @pytest.mark.asyncio
    async def test_get_redis_creates_connection(self):
        bus = RedisStreamingBus()
        fake_redis = AsyncMock()
        with patch(f"{MODULE}.redis.from_url", return_value=fake_redis) as from_url:
            result = await bus._get_redis()
            assert result is fake_redis
            from_url.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_redis_reuses_connection(self):
        bus = RedisStreamingBus()
        fake_redis = AsyncMock()
        bus._redis = fake_redis
        result = await bus._get_redis()
        assert result is fake_redis

    @pytest.mark.asyncio
    async def test_get_redis_when_closed(self, bus):
        bus._closed = True
        with pytest.raises(RuntimeError, match="closed"):
            await bus._get_redis()

    @pytest.mark.asyncio
    async def test_get_pubsub_redis_creates_connection(self):
        bus = RedisStreamingBus()
        fake_redis = AsyncMock()
        with patch(f"{MODULE}.redis.from_url", return_value=fake_redis):
            result = await bus._get_pubsub_redis()
            assert result is fake_redis

    @pytest.mark.asyncio
    async def test_get_pubsub_redis_reuses_connection(self, bus):
        fake_redis = AsyncMock()
        bus._pubsub_redis = fake_redis
        result = await bus._get_pubsub_redis()
        assert result is fake_redis

    @pytest.mark.asyncio
    async def test_get_pubsub_redis_when_closed(self, bus):
        bus._closed = True
        with pytest.raises(RuntimeError, match="closed"):
            await bus._get_pubsub_redis()


# ---------------------------------------------------------------------------
# start_execution
# ---------------------------------------------------------------------------


class TestStartExecution:
    @pytest.mark.asyncio
    async def test_start_execution_sets_state(self, bus_with_redis, redis_mock):
        await bus_with_redis.start_execution("sess-1")

        redis_mock.hset.assert_called_once()
        call_args = redis_mock.hset.call_args
        assert call_args[0][0] == "execution_state:sess-1"
        mapping = call_args[1]["mapping"]
        assert mapping["status"] == "active"
        assert isinstance(mapping["start_time"], int)

        redis_mock.expire.assert_any_call("execution_state:sess-1", 3600)
        redis_mock.delete.assert_called_once_with("timing_buffer:sess-1")

    @pytest.mark.asyncio
    async def test_start_execution_handles_redis_error(
        self, bus_with_redis, redis_mock
    ):
        redis_mock.hset.side_effect = Exception("connection lost")
        await bus_with_redis.start_execution("sess-1")
        # Should not raise


# ---------------------------------------------------------------------------
# complete_execution
# ---------------------------------------------------------------------------


class TestCompleteExecution:
    @pytest.mark.asyncio
    async def test_complete_execution_deletes_state(self, bus_with_redis, redis_mock):
        await bus_with_redis.complete_execution("sess-2")

        redis_mock.delete.assert_called_once_with("execution_state:sess-2")
        redis_mock.expire.assert_called_once_with("timing_buffer:sess-2", 30)

    @pytest.mark.asyncio
    async def test_complete_execution_handles_redis_error(
        self, bus_with_redis, redis_mock
    ):
        redis_mock.delete.side_effect = Exception("timeout")
        await bus_with_redis.complete_execution("sess-2")

    @pytest.mark.asyncio
    async def test_complete_execution_stops_pubsub_listener(
        self, bus_with_redis, redis_mock
    ):
        task = AsyncMock()
        task.done.return_value = True
        bus_with_redis._pubsub_tasks["sess-2"] = task

        await bus_with_redis.complete_execution("sess-2")
        assert "sess-2" not in bus_with_redis._pubsub_tasks


# ---------------------------------------------------------------------------
# _is_execution_active
# ---------------------------------------------------------------------------


class TestIsExecutionActive:
    @pytest.mark.asyncio
    async def test_active(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.return_value = {"status": "active", "start_time": "123"}
        assert await bus_with_redis._is_execution_active("sess-1") is True

    @pytest.mark.asyncio
    async def test_not_active_empty(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.return_value = {}
        assert await bus_with_redis._is_execution_active("sess-1") is False

    @pytest.mark.asyncio
    async def test_not_active_completed(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.return_value = {"status": "completed"}
        assert await bus_with_redis._is_execution_active("sess-1") is False

    @pytest.mark.asyncio
    async def test_redis_error_returns_false(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.side_effect = Exception("fail")
        assert await bus_with_redis._is_execution_active("sess-1") is False


# ---------------------------------------------------------------------------
# _should_buffer_for_timing
# ---------------------------------------------------------------------------


class TestShouldBufferForTiming:
    @pytest.mark.asyncio
    async def test_within_window(self, bus_with_redis, redis_mock):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        redis_mock.hgetall.return_value = {
            "status": "active",
            "start_time": str(now_ms - 5000),  # 5 seconds ago
        }
        assert await bus_with_redis._should_buffer_for_timing("s1") is True

    @pytest.mark.asyncio
    async def test_outside_window(self, bus_with_redis, redis_mock):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        redis_mock.hgetall.return_value = {
            "status": "active",
            "start_time": str(now_ms - 15000),  # 15 seconds ago
        }
        assert await bus_with_redis._should_buffer_for_timing("s1") is False

    @pytest.mark.asyncio
    async def test_not_active(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.return_value = {"status": "completed"}
        assert await bus_with_redis._should_buffer_for_timing("s1") is False

    @pytest.mark.asyncio
    async def test_error_returns_false(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.side_effect = Exception("boom")
        assert await bus_with_redis._should_buffer_for_timing("s1") is False


# ---------------------------------------------------------------------------
# _format_sse_data
# ---------------------------------------------------------------------------


class TestFormatSSE:
    def test_basic(self, bus):
        result = bus._format_sse_data({"type": "token", "content": "hi"})
        assert result.startswith("data: ")
        assert result.endswith("\n\n")
        parsed = json.loads(result[len("data: ") : -2])
        assert parsed == {"type": "token", "content": "hi"}

    def test_unicode(self, bus):
        result = bus._format_sse_data({"text": "héllo"})
        assert "héllo" in result

    def test_error_fallback(self, bus):
        class Unserializable:
            pass

        result = bus._format_sse_data({"bad": Unserializable()})
        assert "error" in result
        assert "Failed to format event" in result


# ---------------------------------------------------------------------------
# get_subscriber_count / get_all_sessions
# ---------------------------------------------------------------------------


class TestSubscriberInfo:
    @pytest.mark.asyncio
    async def test_subscriber_count_empty(self, bus):
        assert await bus.get_subscriber_count("xxx") == 0

    @pytest.mark.asyncio
    async def test_subscriber_count_with_queues(self, bus):
        bus._subscribers["s1"] = {asyncio.Queue(), asyncio.Queue()}
        assert await bus.get_subscriber_count("s1") == 2

    @pytest.mark.asyncio
    async def test_get_all_sessions_empty(self, bus):
        assert await bus.get_all_sessions() == set()

    @pytest.mark.asyncio
    async def test_get_all_sessions(self, bus):
        bus._subscribers["a"] = {asyncio.Queue()}
        bus._subscribers["b"] = {asyncio.Queue()}
        assert await bus.get_all_sessions() == {"a", "b"}


# ---------------------------------------------------------------------------
# append_session_run_into_redis
# ---------------------------------------------------------------------------


class TestAppendSessionRun:
    @pytest.mark.asyncio
    async def test_appends_token(self, bus_with_redis, redis_mock):
        await bus_with_redis.append_session_run_into_redis("s1", "r1", '{"t":"tok"}')
        redis_mock.rpush.assert_called_once_with(
            "session_streams_data:s1:r1", '{"t":"tok"}'
        )
        redis_mock.expire.assert_called_once_with(
            "session_streams_data:s1:r1", time=1800
        )


# ---------------------------------------------------------------------------
# handle_session_run_streaming_status
# ---------------------------------------------------------------------------


class TestHandleStreamingStatus:
    @pytest.mark.asyncio
    async def test_sets_status(self, bus_with_redis, redis_mock):
        await bus_with_redis.handle_session_run_streaming_status("s1", "running", "r1")
        redis_mock.hset.assert_called_once_with(
            "session_streams_data:s1:status", "r1", "running"
        )
        redis_mock.expire.assert_called_once_with(
            "session_streams_data:s1:status", time=3600
        )


# ---------------------------------------------------------------------------
# get_session_run_stream_status
# ---------------------------------------------------------------------------


class TestGetStreamStatus:
    @pytest.mark.asyncio
    async def test_returns_status(self, bus_with_redis, redis_mock):
        redis_mock.hget.return_value = "done"
        result = await bus_with_redis.get_session_run_stream_status("s1", "r1")
        assert result == "done"
        redis_mock.hget.assert_called_once_with("session_streams_data:s1:status", "r1")

    @pytest.mark.asyncio
    async def test_returns_none_when_missing(self, bus_with_redis, redis_mock):
        redis_mock.hget.return_value = None
        result = await bus_with_redis.get_session_run_stream_status("s1", "r1")
        assert result is None


# ---------------------------------------------------------------------------
# get_past_event_for_session_run
# ---------------------------------------------------------------------------


class TestGetPastEvents:
    @pytest.mark.asyncio
    async def test_returns_json_array(self, bus_with_redis, redis_mock):
        redis_mock.lrange.return_value = [
            '{"type":"a"}',
            '{"type":"b"}',
        ]
        result = await bus_with_redis.get_past_event_for_session_run("s1", "r1")
        parsed = json.loads(result)
        assert len(parsed) == 2
        assert parsed[0]["type"] == "a"

    @pytest.mark.asyncio
    async def test_returns_none_when_empty(self, bus_with_redis, redis_mock):
        redis_mock.lrange.return_value = []
        result = await bus_with_redis.get_past_event_for_session_run("s1", "r1")
        assert result is None

    @pytest.mark.asyncio
    async def test_skips_invalid_json(self, bus_with_redis, redis_mock):
        redis_mock.lrange.return_value = [
            '{"type":"ok"}',
            "not-json",
            '{"type":"ok2"}',
        ]
        result = await bus_with_redis.get_past_event_for_session_run("s1", "r1")
        parsed = json.loads(result)
        assert len(parsed) == 2


# ---------------------------------------------------------------------------
# remove_session_run_from_redis
# ---------------------------------------------------------------------------


class TestRemoveSessionRun:
    @pytest.mark.asyncio
    async def test_removes_keys(self, bus_with_redis, redis_mock):
        await bus_with_redis.remove_session_run_from_redis("s1", "r1")
        redis_mock.delete.assert_called_once_with("session_streams_data:s1:r1")
        redis_mock.hdel.assert_called_once_with("session_streams_data:s1:status", "r1")


# ---------------------------------------------------------------------------
# publish
# ---------------------------------------------------------------------------


class TestPublish:
    @pytest.mark.asyncio
    async def test_publish_when_not_active_skips(self, bus_with_redis, redis_mock):
        redis_mock.hgetall.return_value = {}  # not active
        await bus_with_redis.publish("s1", {"type": "token", "content": "hi"})
        redis_mock.publish.assert_not_called()

    @pytest.mark.asyncio
    async def test_publish_active_no_buffer(self, bus_with_redis, redis_mock):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        # First call: _is_execution_active -> active
        # Second call: _should_buffer_for_timing -> outside window
        redis_mock.hgetall.side_effect = [
            {"status": "active", "start_time": str(now_ms)},
            {"status": "active", "start_time": str(now_ms - 20000)},
        ]

        event = {"type": "token", "content": "hello", "run_id": "r1"}
        await bus_with_redis.publish("s1", event)

        redis_mock.publish.assert_called_once()
        call_args = redis_mock.publish.call_args
        assert call_args[0][0] == "session_events:s1"

    @pytest.mark.asyncio
    async def test_publish_active_with_buffer(self, bus_with_redis, redis_mock):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        # Both calls return active within window
        redis_mock.hgetall.side_effect = [
            {"status": "active", "start_time": str(now_ms)},
            {"status": "active", "start_time": str(now_ms - 2000)},
        ]

        event = {"type": "token", "content": "hello", "run_id": "r1"}
        await bus_with_redis.publish("s1", event)

        redis_mock.lpush.assert_called_once()
        redis_mock.publish.assert_called_once()

    @pytest.mark.asyncio
    async def test_publish_adds_timestamp_and_session_id(
        self, bus_with_redis, redis_mock
    ):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        redis_mock.hgetall.side_effect = [
            {"status": "active", "start_time": str(now_ms)},
            {"status": "active", "start_time": str(now_ms - 20000)},
        ]

        event = {"type": "token"}
        await bus_with_redis.publish("s1", event)

        assert "timestamp" in event
        assert event["session_id"] == "s1"

    @pytest.mark.asyncio
    async def test_publish_preserves_existing_timestamp(
        self, bus_with_redis, redis_mock
    ):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        redis_mock.hgetall.side_effect = [
            {"status": "active", "start_time": str(now_ms)},
            {"status": "active", "start_time": str(now_ms - 20000)},
        ]

        event = {"type": "token", "timestamp": 999}
        await bus_with_redis.publish("s1", event)

        assert event["timestamp"] == 999

    @pytest.mark.asyncio
    async def test_publish_handles_pubsub_error(self, bus_with_redis, redis_mock):
        from datetime import datetime

        now_ms = int(datetime.now().timestamp() * 1000)
        redis_mock.hgetall.side_effect = [
            {"status": "active", "start_time": str(now_ms)},
            {"status": "active", "start_time": str(now_ms - 20000)},
        ]
        redis_mock.publish.side_effect = Exception("pub fail")

        await bus_with_redis.publish("s1", {"type": "token"})
        # Should not raise


# ---------------------------------------------------------------------------
# _stop_pubsub_listener
# ---------------------------------------------------------------------------


class TestStopPubsubListener:
    @pytest.mark.asyncio
    async def test_cancels_running_task(self, bus):
        fut = asyncio.get_event_loop().create_future()
        task = asyncio.ensure_future(asyncio.sleep(100))

        bus._pubsub_tasks["s1"] = task
        await bus._stop_pubsub_listener("s1")
        assert task.cancelled()
        assert "s1" not in bus._pubsub_tasks

    @pytest.mark.asyncio
    async def test_noop_when_no_task(self, bus):
        await bus._stop_pubsub_listener("no-such-session")

    @pytest.mark.asyncio
    async def test_noop_when_closed(self, bus):
        bus._closed = True
        await bus._stop_pubsub_listener("s1")

    @pytest.mark.asyncio
    async def test_already_done_task(self, bus):
        task = asyncio.create_task(asyncio.sleep(0))
        await task  # let it finish
        bus._pubsub_tasks["s1"] = task
        await bus._stop_pubsub_listener("s1")
        assert "s1" not in bus._pubsub_tasks


# ---------------------------------------------------------------------------
# clear_session_buffer
# ---------------------------------------------------------------------------


class TestClearSessionBuffer:
    @pytest.mark.asyncio
    async def test_clears_state(self, bus_with_redis, redis_mock):
        await bus_with_redis.clear_session_buffer("s1")
        redis_mock.delete.assert_called_once_with("execution_state:s1")

    @pytest.mark.asyncio
    async def test_handles_error(self, bus_with_redis, redis_mock):
        redis_mock.delete.side_effect = Exception("oops")
        await bus_with_redis.clear_session_buffer("s1")


# ---------------------------------------------------------------------------
# graceful_shutdown
# ---------------------------------------------------------------------------


class TestGracefulShutdown:
    @pytest.mark.asyncio
    async def test_sends_sentinel_to_all_queues(self, bus):
        q1 = asyncio.Queue()
        q2 = asyncio.Queue()
        bus._subscribers = {"s1": {q1}, "s2": {q2}}

        await bus.graceful_shutdown()

        assert bus._shutdown_event.is_set()
        msg1 = q1.get_nowait()
        assert msg1["type"] == "server_shutting_down"
        msg2 = q2.get_nowait()
        assert msg2["type"] == "server_shutting_down"

    @pytest.mark.asyncio
    async def test_idempotent(self, bus):
        await bus.graceful_shutdown()
        await bus.graceful_shutdown()
        assert bus._shutdown_event.is_set()

    @pytest.mark.asyncio
    async def test_handles_full_queue(self, bus):
        q = asyncio.Queue(maxsize=1)
        q.put_nowait({"type": "existing"})
        bus._subscribers = {"s1": {q}}

        await bus.graceful_shutdown()
        assert bus._shutdown_event.is_set()
        # queue still has original item (sentinel was dropped due to full)
        assert q.get_nowait()["type"] == "existing"


# ---------------------------------------------------------------------------
# close
# ---------------------------------------------------------------------------


class TestClose:
    @pytest.mark.asyncio
    async def test_close_cleans_up(self, bus_with_redis, redis_mock):
        bus_with_redis._subscribers["s1"] = {asyncio.Queue()}
        await bus_with_redis.close()

        assert bus_with_redis._closed is True
        redis_mock.close.assert_called()
        assert bus_with_redis._redis is None
        assert bus_with_redis._pubsub_redis is None
        assert bus_with_redis._subscribers == {}

    @pytest.mark.asyncio
    async def test_close_idempotent(self, bus_with_redis, redis_mock):
        await bus_with_redis.close()
        await bus_with_redis.close()
        assert bus_with_redis._closed is True

    @pytest.mark.asyncio
    async def test_close_cancels_tasks(self, bus):
        task = asyncio.create_task(asyncio.sleep(100))
        bus._pubsub_tasks["s1"] = task
        bus._redis = AsyncMock()
        bus._redis.close = AsyncMock()
        bus._pubsub_redis = AsyncMock()
        bus._pubsub_redis.close = AsyncMock()

        await bus.close()
        assert task.cancelled()

    @pytest.mark.asyncio
    async def test_close_handles_redis_close_error(self, bus):
        redis_mock = AsyncMock()
        redis_mock.close = AsyncMock(side_effect=Exception("close fail"))
        bus._redis = redis_mock
        bus._pubsub_redis = redis_mock

        await bus.close()
        assert bus._closed is True
        assert bus._redis is None


# ---------------------------------------------------------------------------
# context manager
# ---------------------------------------------------------------------------


class TestContextManager:
    @pytest.mark.asyncio
    async def test_aenter_aexit(self):
        bus = RedisStreamingBus()
        bus._redis = AsyncMock()
        bus._redis.close = AsyncMock()
        bus._pubsub_redis = AsyncMock()
        bus._pubsub_redis.close = AsyncMock()

        async with bus as b:
            assert b is bus
        assert bus._closed is True


# ---------------------------------------------------------------------------
# subscribe (partial – tests the setup/teardown logic)
# ---------------------------------------------------------------------------


class TestSubscribe:
    @pytest.mark.asyncio
    async def test_subscribe_heartbeat_on_timeout(self, bus_with_redis, redis_mock):
        """Subscriber yields heartbeat when no event arrives within timeout."""
        redis_mock.hgetall.return_value = {}  # not active

        gen = bus_with_redis.subscribe("s1")

        with patch(f"{MODULE}.asyncio.wait_for", side_effect=asyncio.TimeoutError):
            result = await gen.__anext__()
            assert "heartbeat" in result

    @pytest.mark.asyncio
    async def test_subscribe_cleanup_on_cancel(self, bus_with_redis, redis_mock):
        """Subscriber cleans up its queue on cancellation."""
        redis_mock.hgetall.return_value = {}

        gen = bus_with_redis.subscribe("s1")

        async def run_subscribe():
            async for _ in gen:
                break

        task = asyncio.create_task(run_subscribe())
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_subscribe_yields_event(self, bus_with_redis, redis_mock):
        """Subscriber yields event data from the queue."""
        redis_mock.hgetall.return_value = {}

        event = {"type": "token", "content": "hi"}
        call_count = 0

        async def fake_wait_for(coro, timeout):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return event
            raise asyncio.CancelledError()

        gen = bus_with_redis.subscribe("s1")
        with patch(f"{MODULE}.asyncio.wait_for", side_effect=fake_wait_for):
            result = await gen.__anext__()
            assert "token" in result
            assert "hi" in result

    @pytest.mark.asyncio
    async def test_subscribe_shutdown_event_breaks(self, bus_with_redis, redis_mock):
        """Subscriber breaks out when shutdown event is set after timeout."""
        redis_mock.hgetall.return_value = {}
        bus_with_redis._shutdown_event.set()

        gen = bus_with_redis.subscribe("s1")

        with patch(f"{MODULE}.asyncio.wait_for", side_effect=asyncio.TimeoutError):
            events = []
            async for ev in gen:
                events.append(ev)
                if len(events) > 2:
                    break
            # Should have stopped due to shutdown
            assert len(events) <= 1

    @pytest.mark.asyncio
    async def test_subscribe_server_shutting_down_event(
        self, bus_with_redis, redis_mock
    ):
        """Subscriber yields shutdown event then stops."""
        redis_mock.hgetall.return_value = {}

        shutdown_event = {
            "type": "server_shutting_down",
            "message": "shutting down",
        }

        async def fake_wait_for(coro, timeout):
            return shutdown_event

        gen = bus_with_redis.subscribe("s1")
        with patch(f"{MODULE}.asyncio.wait_for", side_effect=fake_wait_for):
            events = []
            async for ev in gen:
                events.append(ev)
            assert len(events) == 1
            assert "server_shutting_down" in events[0]


# ---------------------------------------------------------------------------
# __del__
# ---------------------------------------------------------------------------


class TestDel:
    def test_del_warns_on_unclosed(self, bus):
        bus._redis = MagicMock()
        bus.__del__()
        # just ensure it doesn't raise
