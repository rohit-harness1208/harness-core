"""What the model is told about a tool, on chat and on voice."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclasses.dataclass(frozen=True)
class ParamSpec:
    """One parameter. ``voice_schema`` is the JSON-schema fragment voice
    declares (type, items, enum and its description); None means voice does not
    expose the parameter (chat only)."""

    name: str
    voice_schema: Optional[Mapping[str, Any]] = None

    @property
    def on_voice(self) -> bool:
        return self.voice_schema is not None


@dataclasses.dataclass(frozen=True)
class VoiceBinding:
    """How a voice agent reaches the tool: its route slug and the lines spoken
    while it runs."""

    endpoint_slug: str
    start_msg: str
    delayed_msg: str


@dataclasses.dataclass(frozen=True)
class ToolSpec:
    """A tool's model-facing text and arguments.

    ``chat_description`` and ``voice_description`` are written for their
    surface (voice is spoken, chat has cards), so they may differ; None means
    the tool is not described on that surface. ``args_schema`` is what the
    model fills in (a pydantic model or a JSON schema), without the arguments
    the harness injects (see ``BaseTool.needs``). ``params`` lists every
    parameter either surface exposes (voice takes its parameter schemas from
    them), ``voice_required`` the ones a voice call must send, and ``voice``
    the voice binding (None: not declared on voice).
    """

    name: str
    chat_description: Optional[str] = None
    voice_description: Optional[str] = None
    args_schema: Any = None
    params: Tuple[ParamSpec, ...] = ()
    voice_required: Tuple[str, ...] = ()
    voice: Optional[VoiceBinding] = None

    def voice_properties(self) -> Dict[str, Any]:
        """The ``properties`` of the voice declaration, in spec order."""
        return {p.name: dict(p.voice_schema) for p in self.params if p.on_voice}

    def param_names(self, surface: str) -> Tuple[str, ...]:
        if surface == "voice":
            return tuple(p.name for p in self.params if p.on_voice)
        return tuple(p.name for p in self.params)


__all__ = ["ParamSpec", "ToolSpec", "VoiceBinding"]
