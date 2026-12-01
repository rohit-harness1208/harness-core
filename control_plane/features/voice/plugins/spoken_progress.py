"""The ``spoken_progress`` voice plugin: say what the work is doing while a long answer is awaited.

Off unless a client names it. The notes it enables come from the agent's own tool events ("the assistant is
using query data"), and the speaker puts them in its own words, which can carry internal terms to the caller.
A client whose screen already shows the progress (the status line) leaves it off and the call stays quiet.
"""

from __future__ import annotations

from control_plane.features.voice.plugins.base import VoicePlugin


class SpokenProgress(VoicePlugin):
    name = "spoken_progress"


__all__ = ["SpokenProgress"]
