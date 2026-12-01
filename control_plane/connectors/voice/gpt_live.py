"""OpenAI GPT-Live, connected directly: the browser talks to OpenAI over
WebRTC, our backend creates the session and controls it over a sideband.

Protocol (official docs; field and event names are theirs):

- Create: the browser makes a WebRTC SDP offer and sends it to our backend,
  which posts it with the session config to ``POST /v1/live/sessions`` using
  the project API key and returns OpenAI's SDP answer and ``session.id``.
  GPT-Live has no browser-side ephemeral key: the docs' browser flow is this
  server-side offer/answer exchange ("unified interface"), so the API key never
  leaves the server and audio never passes through it.
  https://developers.openai.com/api/docs/guides/voice-webrtc?api=live
  https://developers.openai.com/api/reference/resources/live/index.md
  (Create session: ``session``, ``transport: {type: "webrtc", sdp}``;
  201 answers ``{"session": {"id"}, "transport": {"type": "webrtc", "sdp"}}``.)
- Session config: ``model``, ``instructions`` (the speaker's prompt),
  ``audio.output.voice``, ``delegation: {"type": "client"}`` (our application
  answers delegated work), ``client.data_channel.allowed_client_events`` (what
  the untrusted browser may send on its data channel), ``safety_identifier``.
- Sideband: ``wss://api.openai.com/v1/live/sessions/{session_id}/attach``
  with ``Authorization: Bearer <key>``; replays the last 3 s of events
  (deduplicated here by ``event_id``); never send ``session.start`` on it.
  https://developers.openai.com/api/docs/guides/voice-server-controls?api=live
- Client delegation: ``session.delegation.created`` carries only
  ``delegation.id`` / ``target`` (no task text), so the controller keeps the
  call's transcript from ``session.input_transcript.delta`` /
  ``session.output_transcript.delta`` and hands it to our agent; the result
  goes back as ``session.commentary.append`` with that ``delegation_id``
  (spoken, paraphrased; ``content`` at most 500 tokens).
  https://developers.openai.com/api/docs/guides/live-delegation
  https://developers.openai.com/api/docs/guides/live-migration
- Close: send ``session.close``; ``session.closed`` (reason, usage) is final.

The connector knows nothing of the agent: the feature that starts a call hands
the controller a ``delegate`` coroutine (one agent turn) and gets a spoken
answer back.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, Protocol
from urllib.parse import quote

import aiohttp
import httpx
from libs.logging.logging import get_logger

from control_plane.config import get_settings
from control_plane.connectors.voice.base import (
    VoiceCall,
    VoiceConnector,
    VoiceConnectorError,
)

logger = get_logger(__name__)

# What the browser may send on its data channel: hang up and mute. Everything
# else (instructions, results, config) is the backend's, over the sideband.
BROWSER_CLIENT_EVENTS = (
    "session.close",
    "session.input_audio.mute",
    "session.input_audio.unmute",
)
# Reflected audio on the sideband: high volume, unused here.
_AUDIO_EVENTS = frozenset({"session.input_audio.append", "session.output_audio.delta"})
ERROR_TEXT = "I could not get that answer right now. Please try again."
_SEEN_EVENTS = 4096


class Sideband(Protocol):
    """The attached WebSocket: JSON events in, JSON commands out."""

    async def send(self, event: dict) -> None: ...

    def events(self) -> AsyncIterator[dict]: ...

    async def close(self) -> None: ...


SidebandFactory = Callable[[str, dict[str, str], float], Awaitable[Sideband]]


@dataclass(frozen=True)
class Delegation:
    """One client delegation, as handed to the agent."""

    delegation_id: str
    session_id: str
    #: the call so far, latest part, as "User: ..." / "Assistant: ..." lines
    transcript: str
    offset_ms: int | None = None
    #: speak a progress line on this delegation while the agent works (the speaker
    #: voices it); None when the call cannot (tests)
    say: Callable[[str], Awaitable[None]] | None = None
    #: tell the speaker the backend is working on this delegation (``session.thinking.append``)
    think: Callable[[str], Awaitable[None]] | None = None
    #: the caller's latest turn as recognised, and how many turns they have had
    user_text: str = ""
    user_index: int = 0

    def query(self) -> str:
        """The agent's question: the transcript and what is asked of it."""
        return (
            "A voice assistant on a live call handed you the user's latest "
            "request. The call so far (speech recognition, may contain "
            "errors):\n"
            f"{self.transcript or '(no transcript yet)'}\n\n"
            "Answer the user's latest request."
        )


Delegate = Callable[[Delegation], Awaitable[Optional[str]]]


def _api_key() -> str:
    key = get_settings().llm.openai_api_key
    value = key.get_secret_value() if key is not None else ""
    if not value:
        raise VoiceConnectorError("OpenAI API key not configured on server", 500)
    return value


def sideband_url(api_url: str, session_id: str) -> str:
    """``wss://.../live/sessions/{session_id}/attach`` for an https API URL."""
    base = api_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://") :]
    return f"{base}/live/sessions/{quote(session_id, safe='')}/attach"


class _AiohttpSideband:
    def __init__(self, http: aiohttp.ClientSession, ws: Any) -> None:
        self._http = http
        self._ws = ws

    async def send(self, event: dict) -> None:
        await self._ws.send_str(json.dumps(event))

    async def events(self) -> AsyncIterator[dict]:
        async for message in self._ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                try:
                    yield json.loads(message.data)
                except ValueError:
                    logger.warning("[gpt_live] sideband sent a non-JSON message")
            elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break

    async def close(self) -> None:
        try:
            await self._ws.close()
        finally:
            await self._http.close()


async def connect_sideband(
    url: str, headers: dict[str, str], timeout: float
) -> Sideband:
    """Attach to a running session (aiohttp WebSocket)."""
    http = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, connect=timeout)
    )
    try:
        ws = await http.ws_connect(url, headers=headers, heartbeat=20.0)
    except BaseException:
        await http.close()
        raise
    return _AiohttpSideband(http, ws)


class GptLiveController:
    """The server side of one GPT-Live call: attach, answer each client
    delegation with ``delegate`` (one agent turn), close cleanly.

    ``run()`` returns when the session closes, the call outlives
    ``max_call_s`` (it then sends ``session.close``), the sideband drops, or
    the task is cancelled; it always cancels pending delegations and closes
    the sideband.
    """

    def __init__(
        self,
        session_id: str,
        delegate: Delegate,
        *,
        api_url: str,
        api_key: str,
        connect: SidebandFactory = connect_sideband,
        delegation_timeout_s: float = 120.0,
        settle_ms: int = 400,
        max_call_s: float = 7260.0,
        connect_timeout_s: float = 15.0,
        close_timeout_s: float = 15.0,
        max_result_chars: int = 1800,
        transcript_chars: int = 6000,
        timeout_text: str = "",
        on_utterance: Optional[Callable[[str, str, int], None]] = None,
        utterance_quiet_s: float = 0.45,
        on_handover: Optional[Callable[["Delegation"], Awaitable[None]]] = None,
    ) -> None:
        #: called the instant a question is handed over, before anything else is done with it: the
        #: speaker invents its own acknowledgement a moment later unless it has been told the work is on
        self._on_handover = on_handover
        self.session_id = session_id
        self._delegate = delegate
        #: told (text, transcript, turn index) when the caller pauses mid-call
        self._on_utterance = on_utterance
        self._utterance_quiet_s = utterance_quiet_s
        self._utterance_task: Optional[asyncio.Task] = None
        self._url = sideband_url(api_url, session_id)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._connect = connect
        self._delegation_timeout_s = delegation_timeout_s
        self._settle_s = settle_ms / 1000.0
        self._max_call_s = max_call_s
        self._connect_timeout_s = connect_timeout_s
        self._close_timeout_s = close_timeout_s
        self._max_result_chars = max_result_chars
        self._transcript_chars = transcript_chars
        self._timeout_text = timeout_text
        self._sideband: Optional[Sideband] = None
        self._send_lock = asyncio.Lock()
        self._attached = asyncio.Event()
        self._closed = asyncio.Event()
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._delegations: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        # [role, text] turns in delivery order
        self._turns: list[list[str]] = []
        self._last_user_at = 0.0
        self.close_reason: Optional[str] = None
        self.usage: Optional[dict] = None

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    # ---------- lifecycle ----------

    async def run(self) -> None:
        start = time.monotonic()
        try:
            async with asyncio.timeout(self._max_call_s):
                self._sideband = await asyncio.wait_for(
                    self._connect(self._url, self._headers, self._connect_timeout_s),
                    self._connect_timeout_s,
                )
                self._attached.set()
                logger.info(
                    f"[gpt_live] attached session={self.session_id} "
                    f"in {time.monotonic() - start:.2f}s"
                )
                async for event in self._sideband.events():
                    await self._dispatch(event)
                    if self._closed.is_set():
                        break
        except TimeoutError:
            logger.warning(
                f"[gpt_live] session={self.session_id} reached the "
                f"{self._max_call_s:.0f}s limit (or failed to attach); closing"
            )
            await self._send_quietly({"type": "session.close"})
        except asyncio.CancelledError:
            logger.info(f"[gpt_live] controller cancelled session={self.session_id}")
            await self._send_quietly({"type": "session.close"})
            raise
        except Exception as exc:
            logger.error(
                f"[gpt_live] controller failed session={self.session_id}: "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            await self._cleanup()
            logger.info(
                f"[gpt_live] controller done session={self.session_id} "
                f"after {time.monotonic() - start:.1f}s "
                f"reason={self.close_reason} usage={self.usage}"
            )

    async def end(self) -> None:
        """Close the session (``session.close``) and wait for ``session.closed``
        (at most ``close_timeout_s``)."""
        if self._closed.is_set():
            return
        try:
            await asyncio.wait_for(self._attached.wait(), self._close_timeout_s)
        except TimeoutError:
            return
        await self._send_quietly({"type": "session.close", "event_id": _id("close")})
        try:
            await asyncio.wait_for(self._closed.wait(), self._close_timeout_s)
        except TimeoutError:
            logger.warning(f"[gpt_live] no session.closed session={self.session_id}")

    async def _cleanup(self) -> None:
        if self._utterance_task is not None:
            self._utterance_task.cancel()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._sideband is not None:
            try:
                await self._sideband.close()
            except Exception as exc:
                logger.debug(f"[gpt_live] sideband close failed: {exc}")
        self._closed.set()

    # ---------- events ----------

    async def _dispatch(self, event: dict) -> None:
        kind = event.get("type")
        if kind in _AUDIO_EVENTS:
            return
        event_id = event.get("event_id")
        if event_id:
            # replayed on (re)attach with their original id
            if event_id in self._seen:
                return
            self._seen[event_id] = None
            if len(self._seen) > _SEEN_EVENTS:
                self._seen.popitem(last=False)
        if kind == "session.input_transcript.delta":
            self._add("User", event.get("delta") or "")
            self._last_user_at = time.monotonic()
            self._watch_pause()
        elif kind == "session.output_transcript.delta":
            self._add("Assistant", event.get("delta") or "")
        elif kind == "session.delegation.created":
            self._on_delegation(event)
        elif kind == "session.closed":
            self.close_reason = event.get("reason")
            self.usage = event.get("usage")
            self._closed.set()
        elif kind == "error":
            error = event.get("error") or {}
            logger.warning(
                f"[gpt_live] error session={self.session_id} "
                f"code={error.get('code')} message={error.get('message')} "
                f"client_event_id={error.get('client_event_id')}"
            )

    def _last_user_text(self) -> str:
        if self._turns and self._turns[-1][0] == "User":
            return " ".join(self._turns[-1][1].split())
        for role, text in reversed(self._turns):
            if role == "User":
                return " ".join(text.split())
        return ""

    def _user_turns(self) -> int:
        return sum(1 for role, _ in self._turns if role == "User")

    def _watch_pause(self) -> None:
        """Tell ``on_utterance`` once the caller has been quiet for a moment."""
        if self._on_utterance is None:
            return
        if self._utterance_task is not None:
            self._utterance_task.cancel()
        self._utterance_task = asyncio.create_task(self._after_pause())

    async def _after_pause(self) -> None:
        await asyncio.sleep(self._utterance_quiet_s)
        try:
            self._on_utterance(
                self._last_user_text(), self.transcript(), self._user_turns()
            )
        except Exception as exc:  # a plugin never breaks the call
            logger.warning(
                f"[gpt_live] on_utterance failed: {type(exc).__name__}: {exc}"
            )

    def _add(self, role: str, delta: str) -> None:
        if not delta:
            return
        if self._turns and self._turns[-1][0] == role:
            self._turns[-1][1] += delta
        else:
            self._turns.append([role, delta])

    def turns(self) -> list[tuple[str, str]]:
        """The whole call as ``(role, text)`` turns ("User" / "Assistant"), in
        order, blank ones dropped: what is saved to the chat when it ends."""
        turns = [(role, " ".join(text.split())) for role, text in self._turns]
        return [(role, text) for role, text in turns if text]

    def transcript(self) -> str:
        """The call so far, latest ``transcript_chars``, one line per turn."""
        lines = [f"{role}: {' '.join(text.split())}" for role, text in self._turns]
        text = "\n".join(line for line in lines if line.split(": ", 1)[1])
        if len(text) > self._transcript_chars:
            text = "..." + text[-self._transcript_chars :]
        return text

    def _on_delegation(self, event: dict) -> None:
        delegation = event.get("delegation") or {}
        delegation_id = delegation.get("id")
        if delegation.get("target") != "client" or not delegation_id:
            return
        if delegation_id in self._delegations:
            return
        self._delegations.add(delegation_id)
        if self._utterance_task is not None:
            self._utterance_task.cancel()  # the question is final now
        task = asyncio.create_task(
            self._handle(delegation_id, event.get("offset_ms")),
            name=f"gpt_live:{self.session_id}:{delegation_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle(self, delegation_id: str, offset_ms: Any) -> None:
        start = time.monotonic()
        if self._on_handover is not None:
            try:  # first of all: the speaker's own acknowledgement is only a moment away
                await self._on_handover(
                    Delegation(
                        delegation_id=delegation_id,
                        session_id=self.session_id,
                        transcript="",
                        think=lambda text: self._send_quietly(
                            {
                                "type": "session.thinking.append",
                                "event_id": _id("thinking"),
                                "delegation_id": delegation_id,
                                "content": _cap(text, 400),
                            }
                        ),
                    )
                )
            except Exception as exc:  # never in the way of the answer
                logger.warning(
                    f"[gpt_live] handover failed: {type(exc).__name__}: {exc}"
                )
        await self._settle()
        settled = time.monotonic()
        request = Delegation(
            delegation_id=delegation_id,
            session_id=self.session_id,
            transcript=self.transcript(),
            offset_ms=offset_ms if isinstance(offset_ms, int) else None,
            user_text=self._last_user_text(),
            user_index=self._user_turns(),
            think=lambda text: self._send_quietly(
                {
                    "type": "session.thinking.append",
                    "event_id": _id("thinking"),
                    "delegation_id": delegation_id,
                    "content": _cap(text, 400),
                }
            ),
            say=lambda text: self._send_quietly(
                {
                    "type": "session.commentary.append",
                    "event_id": _id("progress"),
                    "delegation_id": delegation_id,
                    "content": _cap(text, 400),
                }
            ),
        )
        try:
            answer = await asyncio.wait_for(
                self._delegate(request), self._delegation_timeout_s
            )
        except TimeoutError:
            logger.warning(
                f"[gpt_live] delegation timeout session={self.session_id} "
                f"delegation={delegation_id}"
            )
            answer = self._timeout_text or ERROR_TEXT
        except Exception as exc:
            logger.error(
                f"[gpt_live] delegation failed session={self.session_id} "
                f"delegation={delegation_id}: {type(exc).__name__}: {exc}"
            )
            answer = ERROR_TEXT
        if answer is None:
            # the whole answer was already said, sentence by sentence, as it was written
            logger.info(
                f"[gpt_live] delegation done session={self.session_id} "
                f"delegation={delegation_id} settle={settled - start:.2f}s "
                f"agent={time.monotonic() - settled:.1f}s streamed"
            )
            return
        content = _cap(str(answer or "").strip() or ERROR_TEXT, self._max_result_chars)
        await self._send_quietly(
            {
                "type": "session.commentary.append",
                "event_id": _id("result"),
                "delegation_id": delegation_id,
                "content": content,
            }
        )
        logger.info(
            f"[gpt_live] delegation done session={self.session_id} "
            f"delegation={delegation_id} settle={settled - start:.2f}s "
            f"agent={time.monotonic() - settled:.1f}s result_len={len(content)}"
        )

    async def _settle(self) -> None:
        """Wait for ``settle`` of quiet in the user transcript (at most 3x)."""
        if self._settle_s <= 0:
            return
        deadline = time.monotonic() + 3 * self._settle_s
        while True:
            now = time.monotonic()
            quiet = now - self._last_user_at
            if quiet >= self._settle_s or now >= deadline:
                return
            await asyncio.sleep(min(self._settle_s - quiet, deadline - now))

    async def _send_quietly(self, event: dict) -> None:
        if self._sideband is None:
            return
        try:
            async with self._send_lock:
                await self._sideband.send(event)
        except Exception as exc:
            logger.warning(
                f"[gpt_live] send {event.get('type')} failed "
                f"session={self.session_id}: {type(exc).__name__}: {exc}"
            )


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


class GptLiveVoiceConnector(VoiceConnector):
    """GPT-Live: create a WebRTC session from the browser's SDP offer, and the
    controller that attaches to it."""

    name = "gpt_live"
    live_sessions = True

    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        connect: SidebandFactory = connect_sideband,
    ) -> None:
        """``http`` and ``connect`` replace the network (tests)."""
        self._http = http
        self._connect = connect

    def session_config(
        self, instructions: str, *, safety_identifier: str | None = None
    ) -> dict[str, Any]:
        """The ``session`` of ``POST /v1/live/sessions`` from Settings."""
        voice = get_settings().voice
        delegation: dict[str, Any] = {"type": "client"}
        if voice.gpt_live_acknowledgement_delay_ms is not None:
            delegation["acknowledgement_delay_ms"] = (
                voice.gpt_live_acknowledgement_delay_ms
            )
        session: dict[str, Any] = {
            "model": voice.gpt_live_model,
            "instructions": instructions,
            "audio": {"output": {"voice": voice.gpt_live_voice}},
            "delegation": delegation,
            "client": {
                "data_channel": {"allowed_client_events": list(BROWSER_CLIENT_EVENTS)}
            },
        }
        if safety_identifier:
            session["safety_identifier"] = safety_identifier[:128]
        return session

    async def create_call(
        self, assistant_config: dict[str, Any], session_id: str, run_id: str
    ) -> VoiceCall:
        """``assistant_config`` is the create body: ``{"session": ...,
        "transport": {"type": "webrtc", "sdp": <offer>}}``. ``session_id`` /
        ``run_id`` are ours (logged; OpenAI is not told them)."""
        voice = get_settings().voice
        key = _api_key()
        url = f"{voice.gpt_live_api_url.rstrip('/')}/live/sessions"
        start = time.monotonic()
        try:
            async with self._client() as client:
                response = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json=assistant_config,
                    timeout=voice.gpt_live_http_timeout_s,
                )
        except httpx.RequestError as exc:
            logger.error(f"[gpt_live] create failed: {type(exc).__name__}: {exc}")
            raise VoiceConnectorError(
                f"Failed to connect to GPT-Live: {type(exc).__name__}", 503
            ) from None
        if not response.is_success:
            message = _error_message(response)
            logger.error(
                f"[gpt_live] create rejected status={response.status_code} "
                f"message={message} session={session_id} run={run_id}"
            )
            # A bad offer is the caller's; anything else is upstream's.
            status = 400 if response.status_code in (400, 422) else 502
            raise VoiceConnectorError(
                f"GPT-Live rejected the session: {message}", status
            )
        try:
            data = response.json()
            live_id = data["session"]["id"]
            answer = data["transport"]["sdp"]
        except (ValueError, KeyError, TypeError):
            raise VoiceConnectorError("GPT-Live returned an unexpected answer", 502)
        logger.info(
            f"[gpt_live] session created live={live_id} session={session_id} "
            f"run={run_id} in {time.monotonic() - start:.2f}s"
        )
        return VoiceCall(call_id=live_id, status="created", sdp_answer=answer, raw=data)

    def controller(
        self,
        live_session_id: str,
        delegate: Delegate,
        *,
        timeout_text: str = "",
        on_utterance: Optional[Callable[[str, str, int], None]] = None,
        on_handover: Optional[Callable[[Delegation], Awaitable[None]]] = None,
    ) -> GptLiveController:
        """The server-side controller for a created session (not started)."""
        voice = get_settings().voice
        return GptLiveController(
            live_session_id,
            delegate,
            api_url=voice.gpt_live_api_url,
            api_key=_api_key(),
            connect=self._connect,
            # a backstop: the delegate applies the timeout itself
            delegation_timeout_s=voice.gpt_live_delegation_timeout_s + 5.0,
            settle_ms=voice.gpt_live_delegation_settle_ms,
            max_call_s=voice.gpt_live_max_call_s,
            connect_timeout_s=voice.gpt_live_http_timeout_s,
            close_timeout_s=voice.gpt_live_close_timeout_s,
            max_result_chars=voice.gpt_live_max_result_chars,
            transcript_chars=voice.gpt_live_transcript_chars,
            timeout_text=timeout_text,
            on_utterance=on_utterance,
            utterance_quiet_s=voice.gpt_live_utterance_quiet_ms / 1000.0,
            on_handover=on_handover,
        )

    def _client(self):
        if self._http is None:
            return httpx.AsyncClient()
        return _Borrowed(self._http)


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error") or {}
        return str(error.get("message") or error.get("code") or response.status_code)
    except (ValueError, AttributeError):
        return str(response.status_code)


class _Borrowed:
    """An injected client used as ``async with`` without closing it."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def __aenter__(self) -> httpx.AsyncClient:
        return self._http

    async def __aexit__(self, *exc: object) -> None:
        return None


__all__ = [
    "BROWSER_CLIENT_EVENTS",
    "Delegate",
    "Delegation",
    "ERROR_TEXT",
    "GptLiveController",
    "GptLiveVoiceConnector",
    "Sideband",
    "connect_sideband",
    "sideband_url",
]
