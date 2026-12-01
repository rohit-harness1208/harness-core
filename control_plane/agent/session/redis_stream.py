"""Redis streaming bus: live chat events per session run (pub/sub + buffer).

Copied from ``libs/streaming/streaming_bus_redis.py``. Changes: the Redis URL is
Settings ``orchestration.redis_url`` (``REDIS_URL`` read raw, default
``redis://localhost:6379``, exactly as before; ``redis.url`` has another
default). It is the agent kernel's default ``SessionStore`` plug
(``redis_stream``).
"""

import asyncio
import json
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, Set

import redis.asyncio as redis
from libs.logging.logging import get_logger

from control_plane.agent.session.base import SessionStore
from control_plane.config import get_settings

logger = get_logger(__name__)


class RedisStreamingBus(SessionStore):
    """
    A pub/sub streaming bus that uses Redis for real-time event streaming across workers.
    Uses Redis pub/sub for cross-worker communication during active execution only.
    Real-time streaming only: Events are only streamed during active execution.
    Once execution completes, no more events are streamed to new or existing subscribers.
    """

    name = "redis_stream"

    def __init__(self, buffer_size: int = 50):
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._lock = asyncio.Lock()
        self._buffer_size = buffer_size
        self._redis_url = get_settings().orchestration.redis_url
        self._redis = None
        self._pubsub_redis = None
        self._pubsub_tasks: Dict[str, asyncio.Task] = {}
        self._closed = False
        self._shutdown_event = asyncio.Event()

    async def _get_redis(self):
        """Get Redis connection (lazy initialization)"""
        if self._closed:
            raise RuntimeError("RedisStreamingBus is closed")
        if self._redis is None:
            self._redis = redis.from_url(self._redis_url, decode_responses=True)
        return self._redis

    async def _get_pubsub_redis(self):
        """Get separate Redis connection for pub/sub (lazy initialization)"""
        if self._closed:
            raise RuntimeError("RedisStreamingBus is closed")
        if self._pubsub_redis is None:
            self._pubsub_redis = redis.from_url(self._redis_url, decode_responses=True)
        return self._pubsub_redis

    async def start_execution(self, session_id: str):
        """Start execution state for a session with timing buffer for late subscribers"""
        try:
            redis_client = await self._get_redis()
            # Set execution state to "active" with start timestamp
            execution_state_key = f"execution_state:{session_id}"
            execution_start_time = int(datetime.now().timestamp() * 1000)

            # Store both state and start time
            await redis_client.hset(
                execution_state_key,
                mapping={"status": "active", "start_time": execution_start_time},
            )
            await redis_client.expire(execution_state_key, 3600)  # 1 hour expiry

            # Clear any existing timing buffer
            timing_buffer_key = f"timing_buffer:{session_id}"
            await redis_client.delete(timing_buffer_key)

            logger.debug(
                f"Started execution for session {session_id} at {execution_start_time} - real-time streaming enabled with 10s timing buffer"
            )
        except Exception as e:
            logger.error(f"Error starting execution state: {e}")

    async def complete_execution(self, session_id: str):
        """Complete execution state for a session (stops streaming and clears timing buffer)"""
        try:
            redis_client = await self._get_redis()
            execution_state_key = f"execution_state:{session_id}"
            timing_buffer_key = f"timing_buffer:{session_id}"
            completion_time = int(datetime.now().timestamp() * 1000)

            # Remove execution state (stops streaming)
            await redis_client.delete(execution_state_key)

            # Clear timing buffer after a delay to handle very late subscribers
            await redis_client.expire(
                timing_buffer_key, 30
            )  # Keep buffer for 30 more seconds

            # Clean up pubsub task for this session
            try:
                await self._stop_pubsub_listener(session_id)
            except Exception as e:
                logger.warning(f"Failed to stop pubsub listener for {session_id}: {e}")

            logger.debug(
                f"Completed execution for session {session_id} at {completion_time} - streaming stopped"
            )
        except Exception as e:
            logger.error(f"Error completing execution state: {e}")

    async def _is_execution_active(self, session_id: str) -> bool:
        """Check if execution is currently active for a session"""
        try:
            redis_client = await self._get_redis()
            execution_state_key = f"execution_state:{session_id}"
            state_data = await redis_client.hgetall(execution_state_key)
            return state_data.get("status") == "active"
        except Exception as e:
            logger.error(f"Error checking execution state: {e}")
            return False

    async def is_execution_active(self, session_id: str) -> bool:
        """True while the session streams events (an execution is open on it)."""
        return await self._is_execution_active(session_id)

    async def _should_buffer_for_timing(self, session_id: str) -> bool:
        """Check if we should buffer events for timing (within 10 seconds of execution start)"""
        try:
            redis_client = await self._get_redis()
            execution_state_key = f"execution_state:{session_id}"
            state_data = await redis_client.hgetall(execution_state_key)

            if state_data.get("status") != "active":
                return False

            start_time = int(state_data.get("start_time", 0))
            current_time = int(datetime.now().timestamp() * 1000)
            time_since_start = current_time - start_time

            logger.debug(
                f"Timing check for {session_id}: {time_since_start}ms since start"
            )

            # Buffer for first 10 seconds
            return time_since_start <= 10000
        except Exception as e:
            logger.error(f"Error checking timing buffer: {e}")
            return False

    async def _start_pubsub_listener(self, session_id: str):
        """Start Redis pub/sub listener for a session if not already running"""
        if session_id in self._pubsub_tasks:
            return  # Already listening

        async def listen_to_redis_channel():
            pubsub = None
            try:
                pubsub_redis = await self._get_pubsub_redis()
                pubsub = pubsub_redis.pubsub()
                channel = f"session_events:{session_id}"
                await pubsub.subscribe(channel)

                logger.debug(f"Started listening to channel: {channel}")

                async for message in pubsub.listen():
                    if message["type"] == "message":
                        try:
                            event_data = json.loads(message["data"])

                            # Deliver to local subscribers
                            async with self._lock:
                                if session_id in self._subscribers:
                                    disconnected_queues = set()
                                    for queue in self._subscribers[session_id].copy():
                                        try:
                                            await asyncio.wait_for(
                                                queue.put(event_data.copy()),
                                                timeout=1.0,
                                            )
                                            logger.debug(
                                                f"Delivered event {event_data.get('type')} via pub/sub"
                                            )
                                        except (asyncio.TimeoutError, Exception) as e:
                                            logger.warning(
                                                f"Failed to deliver event: {e}"
                                            )
                                            disconnected_queues.add(queue)

                                    # Remove disconnected queues
                                    for queue in disconnected_queues:
                                        self._subscribers[session_id].discard(queue)

                                    # Clean up empty session
                                    if not self._subscribers[session_id]:
                                        del self._subscribers[session_id]
                                        break  # No more subscribers, stop listening
                        except json.JSONDecodeError as e:
                            logger.error(f"Invalid JSON in pub/sub message: {e}")
            except asyncio.CancelledError:
                logger.debug(f"PubSub listener for {session_id} was cancelled")
                raise
            except Exception as e:
                logger.error(f"Error in pub/sub listener for {session_id}: {e}")
            finally:
                if pubsub:
                    try:
                        await pubsub.unsubscribe()
                        await pubsub.close()
                        logger.debug(
                            f"Stopped listening to channel: session_events:{session_id}"
                        )
                    except Exception as e:
                        logger.warning(f"Error closing pubsub: {e}")

        # Start the listener task
        task = asyncio.create_task(listen_to_redis_channel())
        self._pubsub_tasks[session_id] = task

        # Clean up task when it completes
        def cleanup_task(fut):
            if session_id in self._pubsub_tasks:
                del self._pubsub_tasks[session_id]
                logger.debug(f"Cleaned up pubsub task for session {session_id}")

        task.add_done_callback(cleanup_task)

    async def subscribe(
        self, session_id: str, include_buffered: bool = True
    ) -> AsyncGenerator[str, None]:
        """
        Subscribe to events for a specific session ID.
        Returns an async generator that yields SSE-formatted strings.
        Only streams events during active execution - no buffering.
        """
        queue = asyncio.Queue()

        # Add subscriber to the session
        async with self._lock:
            connection_time = int(datetime.now().timestamp() * 1000)
            if session_id not in self._subscribers:
                self._subscribers[session_id] = set()
            self._subscribers[session_id].add(queue)

            logger.debug(
                f"New subscriber added for session {session_id} at {connection_time}"
            )

            # Check for timing buffer events for late subscribers
            execution_active = await self._is_execution_active(session_id)
            if execution_active:
                # Check if subscriber is within timing buffer window
                should_get_buffer = await self._should_buffer_for_timing(session_id)
                if should_get_buffer:
                    buffer_start_time = int(datetime.now().timestamp() * 1000)
                    try:
                        redis_client = await self._get_redis()
                        timing_buffer_key = f"timing_buffer:{session_id}"

                        # Get buffered events from timing buffer (newest first due to LPUSH)
                        buffered_events_json = await redis_client.lrange(
                            timing_buffer_key, 0, -1
                        )

                        if buffered_events_json:
                            logger.debug(
                                f"Sending {len(buffered_events_json)} events from timing buffer to late subscriber at {buffer_start_time}"
                            )

                            # Reverse the list to get chronological order (oldest first)
                            for event_json in reversed(buffered_events_json):
                                try:
                                    buffered_event = json.loads(event_json)
                                    await asyncio.wait_for(
                                        queue.put(buffered_event), timeout=0.5
                                    )
                                except (
                                    json.JSONDecodeError,
                                    asyncio.TimeoutError,
                                ) as e:
                                    logger.warning(
                                        f"Error processing buffered event: {e}"
                                    )

                    except Exception as e:
                        logger.error(f"Error retrieving timing buffer: {e}")

        # Start Redis pub/sub listener for this session
        await self._start_pubsub_listener(session_id)

        try:
            while True:
                try:
                    event_data = await asyncio.wait_for(queue.get(), timeout=30.0)

                    if event_data.get("type") == "server_shutting_down":
                        yield self._format_sse_data(event_data)
                        break

                    sse_data = self._format_sse_data(event_data)
                    yield sse_data

                    if event_data.get("event_type") == "workflow_complete":
                        break

                except asyncio.TimeoutError:
                    # Fallback: if shutdown was requested while we were waiting, exit
                    # (primary exit is via server_shutting_down sentinel above)
                    if self._shutdown_event.is_set():
                        try:
                            event_data = queue.get_nowait()
                            if event_data.get("type") == "server_shutting_down":
                                yield self._format_sse_data(event_data)
                        except asyncio.QueueEmpty:
                            pass
                        break
                    yield 'data: {"type": "heartbeat"}\n\n'
                    continue

        except asyncio.CancelledError:
            pass  # Client disconnected
        except Exception as e:
            logger.error(f"Error in subscription for session {session_id}: {e}")
        finally:
            # Clean up subscriber
            async with self._lock:
                if session_id in self._subscribers:
                    self._subscribers[session_id].discard(queue)
                    if not self._subscribers[session_id]:
                        del self._subscribers[session_id]
                        logger.debug(
                            f"Removed last subscriber for session {session_id}"
                        )

    async def append_session_run_into_redis(
        self, session_id: str, run_id: str, token: str
    ):
        """Append token to session run event list (O(1) per token via RPUSH)."""
        redis_client = await self._get_redis()
        key = f"session_streams_data:{session_id}:{run_id}"
        await redis_client.rpush(key, token)
        await redis_client.expire(key, time=30 * 60)  # 30 mins

    async def handle_session_run_streaming_status(
        self, session_id: str, status: str, run_id: str
    ):
        """Handle session streaming status."""
        redis_client = await self._get_redis()
        key = f"session_streams_data:{session_id}:status"
        await redis_client.hset(key, run_id, status)
        await redis_client.expire(key, time=1 * 60 * 60)  # 1hr

    async def get_session_run_stream_status(self, session_id: str, run_id: str) -> str:
        """Get the status of a session streaming status."""
        redis_client = await self._get_redis()
        key = f"session_streams_data:{session_id}:status"
        return await redis_client.hget(key, run_id)

    async def get_past_event_for_session_run(self, session_id: str, run_id: str) -> str:
        """Get past events for a session run from Redis list and return as a JSON array string."""
        redis_client = await self._get_redis()
        key = f"session_streams_data:{session_id}:{run_id}"
        elements = await redis_client.lrange(key, 0, -1)
        if not elements:
            return None
        parsed = []
        for el in elements:
            try:
                parsed.append(json.loads(el))
            except json.JSONDecodeError:
                pass
        return json.dumps(parsed, ensure_ascii=False)

    async def remove_session_run_from_redis(self, session_id: str, run_id: str):
        """Remove a session run from redis."""
        redis_client = await self._get_redis()
        token_key = f"session_streams_data:{session_id}:{run_id}"
        await redis_client.delete(token_key)
        status_key = f"session_streams_data:{session_id}:status"
        await redis_client.hdel(status_key, run_id)

    async def publish(self, session_id: str, event_data: Dict[str, Any]):
        """
        Publish an event to all subscribers of a specific session ID.
        Events are streamed during active execution with 10-second timing buffer for late subscribers.
        """
        publish_time = int(datetime.now().timestamp() * 1000)
        logger.debug(
            f"Publishing event type '{event_data.get('type')}' to session {session_id} at {publish_time}"
        )

        # Add timestamp if not present
        if "timestamp" not in event_data:
            event_data["timestamp"] = publish_time

        # Add session_id if not present
        if "session_id" not in event_data:
            event_data["session_id"] = session_id

        # Only stream if execution is active
        execution_active = await self._is_execution_active(session_id)
        if not execution_active:
            logger.debug(
                f"No active execution for session {session_id}, skipping event at {publish_time}"
            )
            return

        # Check if we should buffer for timing (first 10 seconds)
        should_buffer = await self._should_buffer_for_timing(session_id)
        if should_buffer:
            try:
                redis_client = await self._get_redis()
                timing_buffer_key = f"timing_buffer:{session_id}"

                # Add event to timing buffer
                event_json = json.dumps(event_data, ensure_ascii=False)
                await redis_client.lpush(timing_buffer_key, event_json)

                # Set expiration on the buffer
                await redis_client.expire(timing_buffer_key, 60)  # 1 minute expiry

                buffer_size = await redis_client.llen(timing_buffer_key)
                logger.debug(
                    f"Event '{event_data.get('type')}' added to timing buffer at {publish_time} (size: {buffer_size})"
                )

            except Exception as e:
                logger.error(f"Error adding to timing buffer: {e}")

        # Append event data to session using Redis APPEND
        try:
            event_json = json.dumps(event_data, ensure_ascii=False)
            run_id = event_data.get("run_id")
            if run_id:
                await self.append_session_run_into_redis(session_id, run_id, event_json)
                logger.debug(f"Appended event data to session {session_id}")
        except Exception as e:
            logger.error(f"Error appending event data to session: {e}")

        # Publish event via Redis pub/sub for delivery across all workers
        try:
            pubsub_redis = await self._get_pubsub_redis()
            channel = f"session_events:{session_id}"
            event_json = json.dumps(event_data, ensure_ascii=False)

            await pubsub_redis.publish(channel, event_json)
            pubsub_time = int(datetime.now().timestamp() * 1000)

            logger.debug(f"Published event to channel: {channel} at {pubsub_time}")

        except Exception as e:
            logger.error(f"Error publishing to channel: {e}")

    def _format_sse_data(self, data: Dict[Any, Any]) -> str:
        """Format data as Server-Sent Events format"""
        try:
            json_data = json.dumps(data, ensure_ascii=False)
            return f"data: {json_data}\n\n"
        except Exception as e:
            logger.error(f"Error formatting SSE data: {e}")
            return 'data: {"type": "error", "content": "Failed to format event"}\n\n'

    async def get_subscriber_count(self, session_id: str) -> int:
        """Get the number of active subscribers for a session in this worker."""
        async with self._lock:
            return len(self._subscribers.get(session_id, set()))

    async def get_all_sessions(self) -> Set[str]:
        """Get all session IDs that have active subscribers in this worker."""
        async with self._lock:
            return set(self._subscribers.keys())

    async def _stop_pubsub_listener(self, session_id: str):
        """Stop Redis pub/sub listener for a session"""
        try:
            # Check if bus is closed
            if self._closed:
                logger.debug(f"Bus is closed, skipping pubsub cleanup for {session_id}")
                return

            # Safely access the lock and tasks
            if not hasattr(self, "_lock") or not hasattr(self, "_pubsub_tasks"):
                logger.warning(
                    f"Bus not properly initialized, skipping pubsub cleanup for {session_id}"
                )
                return

            async with self._lock:
                # Use pop() to safely remove and get the task in one atomic operation
                task = self._pubsub_tasks.pop(session_id, None)
                if task is not None:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                        except Exception as e:
                            logger.warning(
                                f"Error cancelling pubsub task for {session_id}: {e}"
                            )
                    logger.debug(f"Stopped pubsub listener for session {session_id}")
                else:
                    logger.debug(f"No pubsub listener found for session {session_id}")
        except Exception as e:
            logger.error(
                f"Error stopping pubsub listener for {session_id}: {type(e).__name__}: {e}"
            )

    async def clear_session_buffer(self, session_id: str):
        """Clear the execution state for a session."""
        try:
            redis_client = await self._get_redis()
            execution_state_key = f"execution_state:{session_id}"
            await redis_client.delete(execution_state_key)

            # Also stop pubsub listener
            await self._stop_pubsub_listener(session_id)

            logger.debug(f"Cleared execution state for session {session_id}")
        except Exception as e:
            logger.error(f"Error clearing execution state: {e}")

    async def graceful_shutdown(self):
        """Signal all SSE subscriber loops to exit so the worker can close connections.

        Called via a signal handler (SIGTERM / SIGINT) *before* Uvicorn enters
        its "Waiting for connections to close" loop, so the SSE generators
        break promptly and the worker can shut down without being SIGKILL'd.
        """
        if self._shutdown_event.is_set():
            return
        logger.info(
            "Graceful shutdown requested – signalling %d session(s) to disconnect",
            len(self._subscribers),
        )
        self._shutdown_event.set()

        # Send a client-visible event so the UI can show a message and stop "Thinking..."
        _sentinel = {
            "type": "server_shutting_down",
            "message": "Server is shutting down. Please refresh or try again.",
        }
        async with self._lock:
            for session_id, queues in self._subscribers.items():
                for queue in queues:
                    try:
                        queue.put_nowait(_sentinel)
                    except asyncio.QueueFull:
                        pass

    async def close(self):
        """Close all connections and clean up resources"""
        if self._closed:
            return

        self._closed = True
        logger.debug("Closing RedisStreamingBus...")

        # Cancel all pubsub tasks
        tasks_to_cancel = list(self._pubsub_tasks.values())
        for task in tasks_to_cancel:
            if not task.done():
                task.cancel()

        # Wait for all tasks to complete
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)

        # Close Redis connections
        if self._redis:
            try:
                await self._redis.close()
                logger.debug("Closed main Redis connection")
            except Exception as e:
                logger.warning(f"Error closing Redis connection: {e}")
            finally:
                self._redis = None

        if self._pubsub_redis:
            try:
                await self._pubsub_redis.close()
                logger.debug("Closed pubsub Redis connection")
            except Exception as e:
                logger.warning(f"Error closing pubsub Redis connection: {e}")
            finally:
                self._pubsub_redis = None

        # Clear all data structures
        async with self._lock:
            self._subscribers.clear()
            self._pubsub_tasks.clear()

        logger.debug("RedisStreamingBus closed successfully")

    async def __aenter__(self):
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()

    def __del__(self):
        """Destructor to ensure cleanup"""
        if not self._closed and (
            self._redis or self._pubsub_redis or self._pubsub_tasks
        ):
            logger.warning(
                "RedisStreamingBus was not properly closed. Use async context manager or call close() explicitly."
            )
