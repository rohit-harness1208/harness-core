"""The chat agent's system prompt: core's base, then what a client appends.

The prompt is assembled in one fixed order, stable parts first so a rep's turns
share a long cacheable prefix:

1. ``base.md``: core's rules for Harness as a product (the same for every client;
   its one gap, ``{{client}}``, takes the client's display name).
2. The client's sections (``append``), each in its own ``<tag>``; an empty one
   is left out rather than rendered as an empty tag.
3. The catalog of the skills this session is offered (``skill_library``), when
   there are any.
4. The date, then the client's per-request blocks (``dynamic``: live rep data,
   the record the session was opened from).

A pack only appends. It cannot replace, drop or edit core's text: a subclass
that redefines the layout, its sections or the rendering is rejected when it is
defined, and the client name must be a short single line. How a pack builds
its own sections' wording is its business; it never reaches core's text.

Which prompt a session gets stays the pack's decision: ``matches`` /
``priority`` / ``is_default`` as for any prompt of the ``pre_call`` kind (the
kind core asks a pack for when it opens a chat).

``VoiceAgentPrompt`` is the same machinery on the voice channel over
``prompts/voice/base.md``, the speaker's tiny base (every character is spoken
latency): base, the pack's sections, the date, ``dynamic``. It never lists
skills: the speaker hands data work to the backend agent, whose skills they are.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Dict, Mapping, Optional, Tuple

from control_plane.prompts.base import PromptBuilder, RenderedPrompt
from control_plane.prompts.context import Channel, PromptContext
from control_plane.prompts.layout import Layout, PromptTemplateError
from control_plane.prompts.section import Section
from control_plane.prompts.skills import SkillError, SkillLibrary

BASE = Path(__file__).resolve().parent / "base.md"
VOICE_BASE = Path(__file__).resolve().parent.parent / "voice" / "base.md"
# What only core defines: a pack redefining any of these is rejected.
CORE_ONLY = (
    "layout",
    "core_gaps",
    "_core_values",
    "sections",
    "render",
    "finish",
    "core_text",
    "problems",
    "load_skill",
    "skill_files",
    "offers_skills",
)
# Core's own tags: a pack section may not reuse one (it would read as core's).
CORE_TAGS = frozenset(
    {
        "tools",
        "honesty",
        "answers",
        "lists_and_visuals",
        "compliance",
        "guardrails",
        "skills",
        "speech",
        "turns",
        "backend",
        "ending",
    }
)
MAX_CLIENT_NAME = 60


class AppendOnlyError(TypeError):
    """A pack tried to change core's agent prompt instead of appending to it."""


class AgentPrompt(PromptBuilder):
    """The chat agent's prompt for one client (and, if the pack wants, one tier).

    A pack sets ``client``, ``variant``, ``client_name`` (the ``{{client}}`` of the
    base), and optionally ``append``, ``skill_library``, ``dynamic`` and
    ``surface`` (which wording variant its own sections read).
    """

    abstract = True
    kind = "pre_call"
    channel: ClassVar[Channel] = Channel.CHAT
    layout = BASE

    client_name: ClassVar[Section]
    append: ClassVar[Mapping[str, Section]] = {}
    skill_library: ClassVar[Optional[SkillLibrary]] = None
    dynamic: ClassVar[Mapping[str, Section]] = {}
    offers_skills: ClassVar[bool] = True
    #: the gaps core's base has (a pack fills only ``client``; core fills the rest)
    core_gaps: ClassVar[frozenset] = frozenset({"client"})

    def __init_subclass__(cls, **kwargs) -> None:
        for klass in cls.__mro__:
            if klass.__module__ == __name__:  # core's own classes
                break
            redefined = [name for name in CORE_ONLY if name in klass.__dict__]
            if redefined:
                raise AppendOnlyError(
                    f"{klass.__name__} redefines {', '.join(redefined)}: a client "
                    "appends to core's agent prompt and cannot change it"
                )
        clash = sorted(CORE_TAGS & set(getattr(cls, "append", {})))
        if clash:
            raise AppendOnlyError(f"{cls.__name__} reuses core tags {clash}")
        if not cls.__dict__.get("abstract") and hasattr(cls, "client_name"):
            # set here, not by the pack: the base's one gap is the client's name
            cls.sections = {"client": cls.client_name}
        super().__init_subclass__(**kwargs)

    # ---------- rendering ----------

    def _core_values(self, ctx: PromptContext) -> Dict[str, str]:
        """What fills the gaps of core's base."""
        name = self.client_name.render(ctx).strip()
        if not name or "\n" in name or len(name) > MAX_CLIENT_NAME:
            raise AppendOnlyError(
                f"{self.variant}: the client name must be one short line, got {name!r}"
            )
        return {"client": name}

    def core_text(self, ctx: PromptContext) -> str:
        """Core's base with the client's name (and whatever else core fills)."""
        return Layout.read(self.layout).fill(self._core_values(ctx))

    def render(self, ctx: PromptContext) -> RenderedPrompt:
        ctx = replace(ctx, surface=self.surface)
        parts = [self.core_text(ctx)]
        for tag, section in self.append.items():
            body = section.render(ctx).strip("\n")
            if body.strip():
                parts.append(f"<{tag}>\n{body}\n</{tag}>")
        offered = self.skill_library if self.offers_skills else None
        catalog = offered.catalog(ctx) if offered else ""
        if catalog:
            parts.append(catalog)
        parts.append(f"Current Date: {ctx.now.strftime('%Y-%m-%d')}")
        for section in self.dynamic.values():
            text = section.render(ctx).strip("\n")
            if text.strip():
                parts.append(text)
        return RenderedPrompt("\n\n".join(parts), self.variant, skills_catalog=catalog)

    # ---------- skills ----------

    def load_skill(self, name: str, ctx: PromptContext) -> str:
        """An offered skill's instructions for this session; ``SkillError`` else."""
        if self.skill_library is None:
            raise SkillError("No skills are available in this session.")
        return self.skill_library.render(name, replace(ctx, surface=self.surface))

    def skill_files(self, ctx: PromptContext) -> Dict[str, str]:
        """Every offered skill as a ``SKILL.md`` text, by name."""
        if self.skill_library is None:
            return {}
        return self.skill_library.files(replace(ctx, surface=self.surface))

    # ---------- startup check ----------

    @classmethod
    def problems(cls) -> Tuple[str, ...]:
        found = []
        try:
            gaps = Layout.read(cls.layout).gaps
        except PromptTemplateError as exc:
            return (f"{cls.variant}: {exc}",)
        if gaps != cls.core_gaps:
            found.append(f"{cls.variant}: core base gaps {sorted(gaps)}")
        sections = [cls.client_name, *cls.append.values(), *cls.dynamic.values()]
        for section in sections:
            found.extend(section.problems())
        if cls.skill_library is not None:
            found.extend(cls.skill_library.problems())
        return tuple(found)


#: what the speaker does while the backend works, unless the pack says otherwise
DEFAULT_WAIT = 'say one short filler ("One moment, let me check."), then stay quiet.'
MAX_WAIT = 240


class VoiceAgentPrompt(AgentPrompt):
    """The voice agent's prompt (the speaker's): core's voice base, then what
    the pack appends; no skills catalog.

    A pack may set ``wait``: what the speaker says while the backend works (one
    short sentence; ``"say nothing."`` for a client whose answers arrive fast
    enough that a filler only gets in the way)."""

    abstract = True
    channel: ClassVar[Channel] = Channel.VOICE
    layout = VOICE_BASE
    offers_skills = False
    core_gaps = frozenset({"client", "wait"})
    wait: ClassVar[str] = DEFAULT_WAIT

    def _core_values(self, ctx: PromptContext) -> Dict[str, str]:
        values = super()._core_values(ctx)
        wait = self.wait.strip()
        if not wait or "\n" in wait or len(wait) > MAX_WAIT:
            raise AppendOnlyError(
                f"{self.variant}: wait must be one short line, got {wait!r}"
            )
        return {**values, "wait": wait}


__all__ = [
    "AgentPrompt",
    "AppendOnlyError",
    "BASE",
    "CORE_TAGS",
    "DEFAULT_WAIT",
    "VOICE_BASE",
    "VoiceAgentPrompt",
]
