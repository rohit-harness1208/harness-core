"""The ``ready_ack`` voice plugin: tell the speaker the backend is on it.

Left alone, the speech model makes up its own acknowledgement ("One sec, checking that") a moment
after it hands a question over. Telling it right away that the backend is working keeps it quiet, or
lets the client's persona decide what, if anything, to say while it waits.
"""

from __future__ import annotations

from typing import Any

from control_plane.features.voice.plugins.base import CallScope, VoicePlugin

# Plain words, no internal terms: the speaker sometimes says this aloud (as its own acknowledgement), and a
# client must never hear how the work is done.
THINKING_TEXT = (
    "Working on it. The answer arrives as commentary: say nothing until it does, "
    "and never mention this note."
)


class ReadyAck(VoicePlugin):
    name = "ready_ack"

    async def acknowledge(self, call: CallScope, delegation: Any) -> None:
        think = getattr(delegation, "think", None)
        if think is not None:
            await think(THINKING_TEXT)


__all__ = ["THINKING_TEXT", "ReadyAck"]
