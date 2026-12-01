"""The ``speculate`` voice plugin: start the turn before the question is final.

When the caller pauses, the agent's turn starts on what they have said so far. If the question handed
over is exactly that one (same words, same turn), the turn is adopted and its answer is usually ready or
nearly so; otherwise it is dropped and a normal turn runs, so the answer is never worse than without it.
Until adoption the turn changes nothing (``agent.speculation``): reads, computing and drawing go ahead,
anything that could write waits at its call. Its cards and progress are held back until then too.
"""

from __future__ import annotations

from typing import Any, Optional

from libs.logging.logging import get_logger

from control_plane.features.voice.plugins.base import (
    CallScope,
    Running,
    Utterance,
    VoicePlugin,
    question_key,
)

logger = get_logger(__name__)


class Speculate(VoicePlugin):
    name = "speculate"
    needs_adaptive = (
        True  # the hold on writes lives in the adaptive add-on's tool middleware
    )

    def on_utterance(self, call: CallScope, utterance: Utterance) -> None:
        if not utterance.text.strip():
            return
        state = call.state(self.name)
        running: Optional[Running] = state.get("running")
        if running is not None and running.key == utterance.key and not running.failed:
            return
        if running is not None:
            running.drop()  # the caller said more: that question is gone
        state["running"] = call.start(
            utterance.transcript, key=utterance.key, speculative=True
        )

    def claim(self, call: CallScope, delegation: Any) -> Optional[Running]:
        state = call.state(self.name)
        running: Optional[Running] = state.pop("running", None)
        if running is None:
            return None
        key = question_key(
            getattr(delegation, "user_text", ""), getattr(delegation, "user_index", 0)
        )
        if running.key == key and not running.failed:
            logger.info("[speculate] adopted a turn started before the question ended")
            return running
        running.drop()
        logger.info("[speculate] dropped a turn: the question changed")
        return None

    def end(self, call: CallScope) -> None:
        running: Optional[Running] = call.state(self.name).pop("running", None)
        if running is not None:
            running.drop()


__all__ = ["Speculate"]
