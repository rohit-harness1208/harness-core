"""Live voice calls: the browser talks to the voice provider directly (GPT-Live
over WebRTC), our backend starts the session and controls it server-side.

A client picks its voice connector in ``config.yaml`` (``connectors.voice``);
this service serves the ones with ``live_sessions`` (``gpt_live``). Starting a
call:

1. the speaker's instructions are the client's voice agent prompt (core's voice
   base plus what the pack appends: ``VoiceAgentPrompt``, the ``pre_call``
   prompt of the voice channel);
2. the connector creates the session from the browser's SDP offer and returns
   the SDP answer the browser applies;
3. a controller task attaches to the session and answers each delegation with
   one agent turn (``AgentOrchestration.ask``: core ``ask_agent``'s request,
   timeout and spoken clean-up) as the signed-in user.

One conversation across text and voice: a call started with a chat
``session_id`` (the caller's own) continues that chat. Its earlier turns
(latest ``gpt_live_history_chars``, tool steps left out) go into the speaker's
instructions and are the history each delegated agent turn sees. Without one,
the call gets a new voice session. When the call ends its transcript is saved
as a ``voice`` run of that session, so the chat shows it and the next text
turn reads it like any other run.

Controllers live in this process, one task per call, bounded by the
connector's call limit; ``end`` closes one (its owner only), ``aclose`` all of
them (shutdown).
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from libs.logging.logging import get_logger

from control_plane.agent import AgentOrchestration
from control_plane.agent.narration import Narrator
from control_plane.auth import User
from control_plane.config import get_settings
from control_plane.connectors import registry
from control_plane.connectors.voice import VoiceConnectorError
from control_plane.features.voice.domain.errors import VoiceRequestError
from control_plane.features.voice.plugins.base import CallScope, Running, Utterance
from control_plane.features.voice.services.card_relay import CardRelay
from control_plane.features.voice.services.transcript import (
    build_plaintext_transcript,
)
from control_plane.prompts.provider import BasePromptProvider
from control_plane.tenancy import get_extensions, get_tenant_context

logger = get_logger(__name__)

# One SDP offer is a few kB; refuse anything absurd before calling out.
MAX_SDP_CHARS = 64 * 1024
TIMEOUT_TEXT = "I could not get that answer in time. Please ask again."
HISTORY_HEADER = (
    "<conversation_so_far>\n"
    "This call continues a conversation the user already had with you in "
    "chat. Use it for context; do not repeat it back.\n"
)
HISTORY_FOOTER = "\n</conversation_so_far>"


def _text(content: Any) -> str:
    """A stored message's text: a string, or its text content blocks."""
    if isinstance(content, list):
        content = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )
    return " ".join(str(content or "").split())


def chat_history(runs: list, max_chars: int) -> list[dict]:
    """The conversation in ``runs`` (oldest first) as plain user / assistant
    messages (stored dicts), tool steps and empty turns left out, keeping the
    latest that fit in ``max_chars``."""
    if max_chars <= 0:
        return []
    messages = []
    for run in runs:
        for message in (run.get("data") or {}).get("messages") or []:
            kind = message.get("type")
            if kind not in ("human", "ai"):
                continue
            text = _text((message.get("data") or {}).get("content"))
            if text:
                messages.append({"type": kind, "data": {"content": text}})
    kept: list[dict] = []
    used = 0
    for message in reversed(messages):
        used += len(message["data"]["content"])
        if used > max_chars:
            break
        kept.append(message)
    return list(reversed(kept))


def history_section(history: list[dict]) -> str:
    """``history`` as a block appended to the speaker's instructions."""
    lines = [
        f"{'User' if m['type'] == 'human' else 'Assistant'}: {m['data']['content']}"
        for m in history
    ]
    return HISTORY_HEADER + "\n".join(lines) + HISTORY_FOOTER


def call_messages(turns: list[tuple[str, str]], run_id: str) -> list[dict]:
    """A finished call's ``(role, text)`` turns as a voice run's messages."""
    messages = []
    for role, text in turns:
        if role == "User":
            data = {"content": text, "type": "human"}
            kind = "human"
        else:
            data = {"content": [{"type": "text", "text": text, "index": 0}]}
            data["type"] = kind = "ai"
        data["additional_kwargs"] = {"run_id": run_id}
        messages.append({"type": kind, "data": data})
    return messages


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def configured_connector_name() -> str:
    """The deployed client's voice connector (``connectors.voice``)."""
    return get_tenant_context().config.connectors.voice


def serves_live_calls(name: Optional[str] = None) -> bool:
    """Whether the client's voice connector starts live browser sessions."""
    connector = registry.voice(name or configured_connector_name())
    return bool(getattr(connector, "live_sessions", False))


class _Call:
    def __init__(self, owner: str, controller: Any, task: asyncio.Task) -> None:
        self.owner = owner
        self.controller = controller
        self.task = task


def _sink(observer: Any) -> Any:
    async def sink(item: Any) -> None:
        observer.observe(item)

    return sink


class LiveCalls:
    """Start, end and track this process's live voice calls."""

    def __init__(
        self,
        connector_factory: Optional[Callable[[], Any]] = None,
        orchestration: Optional[Any] = None,
        prompt_provider: Optional[BasePromptProvider] = None,
        conversations: Optional[Any] = None,
        plugins: Optional[Any] = None,
    ) -> None:
        self._plugins = plugins
        self._connector_factory = connector_factory
        self._orchestration = orchestration
        self._prompt_provider = prompt_provider
        self._conversations = conversations
        self._calls: dict[str, _Call] = {}
        #: agent turns still building their card after the answer was spoken
        self._behind: set[asyncio.Future] = set()

    # ---------- collaborators ----------

    def _connector(self) -> Any:
        if self._connector_factory is not None:
            return self._connector_factory()
        name = configured_connector_name()
        if not serves_live_calls(name):
            raise VoiceRequestError(
                409, f"This client's voice connector ({name}) has no live calls"
            )
        return registry.voice(name)()

    @property
    def orchestration(self) -> Any:
        if self._orchestration is None:
            self._orchestration = AgentOrchestration()
        return self._orchestration

    @property
    def conversations(self) -> Any:
        """Sessions and runs (``Conversations``)."""
        if self._conversations is None:
            from control_plane.features.conversations import Conversations

            self._conversations = Conversations()
        return self._conversations

    def _prompts(self) -> BasePromptProvider:
        if self._prompt_provider is None:
            self._prompt_provider = get_extensions().get(BasePromptProvider)
        return self._prompt_provider

    def _voice_plugins(self) -> tuple:
        """The voice-turn plugins: the ones given, else the client's (its ``voice_plugins``)."""
        if self._plugins is not None:
            return tuple(self._plugins)
        return self.orchestration.voice_plugins

    # ---------- calls ----------

    @property
    def active(self) -> dict[str, _Call]:
        return dict(self._calls)

    async def start(
        self,
        user: User,
        sdp_offer: str,
        tenant: str,
        session_id: Optional[str] = None,
        design_system: Optional[dict] = None,
    ) -> dict[str, Any]:
        """Create the session from the browser's offer and start its controller.

        ``session_id``: the caller's chat session this call continues (404 when
        it is not theirs); omitted, the call gets a new voice session. Returns
        what the browser needs next: the SDP answer to apply, the Live session
        id, our session id, the provider and model."""
        sdp = (sdp_offer or "").strip()
        if not sdp:
            raise VoiceRequestError(400, "An SDP offer is required")
        if len(sdp) > MAX_SDP_CHARS:
            raise VoiceRequestError(413, "SDP offer is too large")
        # An SDP ends its last line with CRLF and OpenAI's parser rejects one that does
        # not ("failed to unmarshal SDP: EOF"); the strip above removed it.
        sdp = "\r\n".join(sdp.splitlines()) + "\r\n"
        connector = self._connector()
        history: list[dict] = []
        if session_id:
            if not await self.conversations.owns_session(session_id, user.sub):
                raise VoiceRequestError(404, "Session not found")
            history = chat_history(
                self.conversations.list_runs(session_id),
                get_settings().voice.gpt_live_history_chars,
            )
        new_session = not session_id
        session_id = session_id or str(uuid.uuid4())
        rep = user.provider_user_id or user.sub
        instructions = self._prompts().get_assist_prompt(rep, tenant)
        if history:
            instructions = f"{instructions}\n\n{history_section(history)}"
        session = connector.session_config(
            instructions, safety_identifier=_safety_identifier(user.sub)
        )
        run_id = str(uuid.uuid4())
        try:
            call = await connector.create_call(
                {"session": session, "transport": {"type": "webrtc", "sdp": sdp}},
                session_id=session_id,
                run_id=run_id,
            )
        except VoiceConnectorError as error:
            raise VoiceRequestError(error.status_code, error.detail) from None
        live_id = call.call_id
        started_ms = _now_ms()
        if new_session:
            await self._create_session(session_id, user)

        # cards the agent builds while answering are shown in the call's chat
        relay = CardRelay(self.orchestration.session_store, session_id, live_id)

        def start_turn(
            query: str, *, key: str = "", speculative: bool = False
        ) -> Running:
            """The agent's turn on ``query`` for this call (events go to whoever attaches)."""
            settings = get_settings().voice

            async def run(on_event: Any) -> str:
                return await self.orchestration.ask(
                    query,
                    user_id=user.sub,
                    provider_user_id=user.provider_user_id,
                    persona=None,
                    session_id=session_id,
                    timeout=settings.gpt_live_delegation_timeout_s,
                    # room for spoken_answer's truncation note under the cap
                    max_chars=settings.gpt_live_max_result_chars - 60,
                    history=history,
                    on_event=on_event,
                    # the call's conversation: cards it builds are the chat's cards
                    thread_id=session_id,
                    session_metadata=(
                        {"design_system": design_system} if design_system else None
                    ),
                )

            return Running(key, run, speculative=speculative)

        scope = CallScope(
            start=start_turn, spoken=lambda text: self.orchestration.spoken(text)
        )
        plugins = self._voice_plugins()

        async def delegate(delegation: Any) -> str:
            settings = get_settings().voice
            # a plugin may already have the turn running for exactly this question
            running = next(
                (r for r in (p.claim(scope, delegation) for p in plugins) if r), None
            ) or start_turn(delegation.query())
            # while the agent works the caller hears what it is doing (progress lines
            # on this delegation); the final answer is the delegation's result
            # spoken progress notes are opt-in (``spoken_progress``): a client whose screen shows the progress
            # keeps the call quiet, and the notes' internal terms never reach the caller
            narrator = Narrator(
                getattr(delegation, "say", None)
                if any(p.name == "spoken_progress" for p in plugins)
                else None
            )
            observers = [
                o for o in (p.observer(scope, delegation) for p in plugins) if o
            ]
            seen: dict[str, int] = {}

            async def on_event(item: Any) -> None:
                kind = item.get("event_type") if isinstance(item, dict) else None
                seen[str(kind)] = seen.get(str(kind), 0) + 1
                await narrator.observe(item)
                await relay.observe(item)

            turn = running.turn
            narrator.start()
            streamer = next((o for o in observers if hasattr(o, "finish")), None)

            async def rest(whole: str) -> Optional[str]:
                """What is left to say. A streamed answer has said its sentences already: only the end
                of it (maybe nothing) remains, and ``None`` means nothing more to say."""
                if streamer is not None and streamer.streamed:
                    return (await streamer.finish()) or None
                return whole

            try:
                await running.attach([on_event, *[_sink(o) for o in observers]])
                if not observers:
                    return await turn
                try:
                    await asyncio.wait(
                        {turn, *[o.future for o in observers]},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    running.drop()  # the delegation was dropped: don't leave the turn running
                    raise
                early = next((o for o in observers if o.future.done()), None)
                if turn.done() or early is None:
                    return await rest(await turn)
                logger.info(
                    "[live_call] early answer spoken; the card builds behind it"
                )
                self._behind.add(turn)
                turn.add_done_callback(self._turn_finished)
                if streamer is not None and streamer.streamed:
                    return await rest("")
                return self.orchestration.spoken(
                    early.future.result(), settings.gpt_live_max_result_chars - 60
                )
            finally:
                for o in observers:
                    o.cancel()
                await narrator.stop()
                logger.debug("[live_call] delegation run events: %s", seen)

        async def on_handover(delegation: Any) -> None:
            for plugin in plugins:
                await plugin.acknowledge(scope, delegation)

        def on_utterance(text: str, transcript: str, index: int) -> None:
            utterance = Utterance(text=text, transcript=transcript, index=index)
            for plugin in plugins:
                plugin.on_utterance(scope, utterance)

        controller = connector.controller(
            live_id,
            delegate,
            timeout_text=TIMEOUT_TEXT,
            on_utterance=on_utterance if plugins else None,
            on_handover=on_handover if plugins else None,
        )
        task = asyncio.create_task(
            self._run(
                controller,
                live_id,
                session_id,
                run_id,
                user,
                started_ms,
                relay,
                plugins,
                scope,
            ),
            name=f"live_call:{live_id}",
        )
        self._calls[live_id] = _Call(user.sub, controller, task)
        task.add_done_callback(lambda _t, key=live_id: self._calls.pop(key, None))
        logger.info(
            f"[live_call] started live={live_id} session={session_id} "
            f"provider={connector.name} active={len(self._calls)}"
        )
        return {
            "provider": connector.name,
            "session_id": session_id,
            "live_session_id": live_id,
            "model": session.get("model"),
            "sdp_answer": call.sdp_answer,
        }

    async def _run(
        self,
        controller: Any,
        live_id: str,
        session_id: str,
        run_id: str,
        user: User,
        started_ms: int,
        relay: Any = None,
        plugins: tuple = (),
        scope: Any = None,
    ) -> None:
        """Run the call's controller; when it ends, save the call to the chat."""
        start = time.monotonic()
        try:
            await controller.run()
        finally:
            for plugin in plugins:
                try:
                    plugin.end(scope)
                except Exception:  # a plugin never blocks the save
                    logger.warning(
                        "[live_call] a voice plugin failed to end: %s", plugin.name
                    )
            if relay is not None:
                try:
                    await relay.end()
                except Exception:  # the chat's stream state never blocks the save
                    logger.warning("[live_call] could not close the call's stream")
            await self._save_call(
                controller,
                live_id,
                session_id,
                run_id,
                user,
                started_ms,
                time.monotonic() - start,
            )

    async def _save_call(
        self,
        controller: Any,
        live_id: str,
        session_id: str,
        run_id: str,
        user: User,
        started_ms: int,
        duration_s: float,
    ) -> None:
        """Save the call's transcript as a ``voice`` run of its session (nothing
        when nobody spoke). A failure is logged, never raised."""
        turns = controller.turns() if hasattr(controller, "turns") else []
        if not turns:
            return
        messages = call_messages(turns, run_id)
        try:
            await self.conversations.save_voice_call_run(
                session_id,
                live_id,
                run_id,
                messages,
                user_id=user.sub,
                voice_session_start_time=started_ms,
                session_type="voice",
                session_duration=round(duration_s, 1),
                plaintext_transcript=build_plaintext_transcript(messages),
            )
            logger.info(
                f"[live_call] saved live={live_id} session={session_id} "
                f"run={run_id} turns={len(turns)}"
            )
        except Exception as exc:
            logger.error(
                f"[live_call] saving the call failed live={live_id} "
                f"session={session_id}: {type(exc).__name__}: {exc}"
            )

    async def _create_session(self, session_id: str, user: User) -> None:
        """A new voice session row for a call that continues no chat."""
        now = _now_ms()
        item = {
            "sessionId": session_id,
            "userId": user.sub,
            "providerUserId": user.provider_user_id or user.sub,
            "tamUserIdProvided": False,
            "sessionType": "voice",
            "originalSessionType": "voice",
            "callId": None,
            "messageCount": 0,
            "conversationTurns": 0,
            "firstQuery": "Voice session",
            "updatedAt": now,
            "createdAt": now,
            "entityType": "SESSION",
        }
        try:
            await self.conversations.upsert_session(item)
        except Exception as exc:
            logger.warning(f"[live_call] session upsert failed {session_id}: {exc}")

    async def end(self, user: User, live_session_id: str) -> bool:
        """Close one of the user's calls; False when it is not running here."""
        call = self._calls.get(live_session_id)
        if call is None:
            return False
        if call.owner != user.sub:
            raise VoiceRequestError(404, "Call not found")
        await call.controller.end()
        await _finish(call.task)
        # the done-callback also removes it, but only on a later loop turn: the call is
        # over when end() returns, so it must not still be listed as active
        self._calls.pop(live_session_id, None)
        return True

    @staticmethod
    def _log_failed(turn: asyncio.Future) -> None:
        if not turn.cancelled() and turn.exception() is not None:
            logger.warning(
                "[live_call] a turn failed after its answer was spoken: %s",
                turn.exception(),
            )

    def _turn_finished(self, turn: asyncio.Future) -> None:
        self._behind.discard(turn)
        self._log_failed(turn)

    async def aclose(self) -> None:
        """Close every running call (shutdown)."""
        for turn in list(self._behind):
            turn.cancel()
        calls = list(self._calls.values())
        await asyncio.gather(
            *(c.controller.end() for c in calls), return_exceptions=True
        )
        for call in calls:
            await _finish(call.task)


async def _finish(task: asyncio.Task, grace: float = 1.0) -> None:
    """Let the controller task end by itself, else cancel it."""
    if task.done():
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), grace)
    except (TimeoutError, asyncio.CancelledError):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    except Exception:
        pass


def _safety_identifier(user_sub: str) -> str:
    """A stable, non-identifying id for OpenAI's abuse monitoring."""
    return hashlib.sha256(user_sub.encode()).hexdigest()


__all__ = [
    "LiveCalls",
    "MAX_SDP_CHARS",
    "TIMEOUT_TEXT",
    "call_messages",
    "chat_history",
    "history_section",
    "serves_live_calls",
]
