"""Generic Server-Sent Events emitter — reusable touchpoint streaming.

A caller `await emit(...)`s progress events at checkpoints; a route consumes
`stream()` as an SSE body. Every event is the uniform envelope:

    {seq, phase, step, status, message, detail, ts}

Not specific to CRM — any multi-step backend flow can stream progress through it.
Use ``run_streamed(emitter, work)`` to run the work as a task while streaming, with
automatic terminal ``error`` on exception and stream close.
"""

import asyncio
import json
import os
import time
from typing import Any, AsyncIterator, Awaitable, Callable

_SENTINEL = object()

# Raw exception text is only useful (and safe) to surface to the client on a
# dev box or the shared dev environment — qa/prod get a generic message so we
# never leak internal error detail (stack-adjacent strings, field/record ids,
# credentials-adjacent text) to a rep's browser. Matches this repo's existing
# ENVIRONMENT convention (dev/qa/prod — see .env*, libs/sentry/config.py).
_DETAIL_SAFE_ENVIRONMENTS = {"dev", "local"}
_GENERIC_SUBMIT_ERROR = "Something went wrong while submitting. Please try again."


class SseEmitter:
    def __init__(self) -> None:
        self._queue: asyncio.Queue = asyncio.Queue()
        self._seq = 0

    async def emit(
        self,
        phase: str,
        step: str,
        status: str = "ok",
        message: str = "",
        detail: dict | None = None,
    ) -> dict:
        """Enqueue one envelope event. status ∈ started|ok|skipped|failed."""
        self._seq += 1
        event = {
            "seq": self._seq,
            "phase": phase,
            "step": step,
            "status": status,
            "message": message,
            "detail": detail or {},
            "ts": int(time.time() * 1000),
        }
        await self._queue.put(event)
        return event

    async def close(self) -> None:
        await self._queue.put(_SENTINEL)

    async def stream(self) -> AsyncIterator[str]:
        """Yield SSE-formatted chunks until ``close()`` is called."""
        while True:
            item = await self._queue.get()
            if item is _SENTINEL:
                return
            yield format_sse(item)


class NullEmitter(SseEmitter):
    """No-op emitter so flows can always call ``emit`` (non-streaming callers)."""

    async def emit(self, *args: Any, **kwargs: Any) -> dict:  # noqa: D401
        return {}

    async def close(self) -> None:
        return None


def format_sse(event: dict) -> str:
    """One SSE frame: named event (the step) + JSON data."""
    return f"event: {event.get('step', 'message')}\ndata: {json.dumps(event, default=str)}\n\n"


async def run_streamed(
    emitter: SseEmitter,
    work: Callable[[SseEmitter], Awaitable[Any]],
) -> AsyncIterator[str]:
    """Run ``work(emitter)`` as a task and stream its events. On exception, emit a
    terminal ``error`` event; always close the stream and await the task."""

    async def _runner() -> None:
        try:
            await work(emitter)
        except Exception as exc:  # terminal, surfaced to the client
            env = (os.getenv("ENVIRONMENT") or "").strip().lower()
            if env in _DETAIL_SAFE_ENVIRONMENTS:
                # Some exceptions (e.g. httpx.ReadTimeout) have an empty str() —
                # fall back to a typed repr so the detail is never blank.
                message = "Something went wrong. Please try again."
                detail = {"error": str(exc) or repr(exc) or exc.__class__.__name__}
            else:
                # qa/prod (or an unset/unexpected ENVIRONMENT — fail closed, never
                # leak): a rep never needs the raw exception text, and it can carry
                # internal detail (record ids, field names) that isn't theirs to see.
                message = _GENERIC_SUBMIT_ERROR
                detail = {}
            await emitter.emit("error", "error", "failed", message, detail)
        finally:
            await emitter.close()

    task = asyncio.create_task(_runner())
    try:
        async for chunk in emitter.stream():
            yield chunk
    finally:
        await task
