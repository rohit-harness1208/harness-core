"""The base class every prompt is built on.

A prompt is a layout (a markdown file of fixed wording with ``{{gaps}}``) plus one section
per gap. The class declares what it is (``variant``, ``kind``, ``client``) and when it
applies (``matches``, ``priority``, ``is_default``); defining a concrete subclass checks
the required attributes and registers it, so a prompt missing a part cannot even load.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Mapping, Optional, Tuple

from control_plane.prompts.context import PromptContext
from control_plane.prompts.layout import Layout, PromptTemplateError
from control_plane.prompts.registry import registry
from control_plane.prompts.section import Section


@dataclass(frozen=True)
class RenderedPrompt:
    """The text the model reads, and which prompt variant produced it.

    ``skills_catalog`` is the part of ``text`` that lists the session's skills
    (agent prompts only), so a runtime with its own skills support can leave it
    out."""

    text: str
    variant: str
    skills_catalog: str = ""


class PromptBuilder:
    """A prompt: a layout filled by sections.

    Subclasses that only add shared parts for a family of prompts set ``abstract = True``
    and are neither checked nor registered.
    """

    abstract: ClassVar[bool] = True
    REQUIRED: ClassVar[Tuple[str, ...]] = (
        "client",
        "kind",
        "variant",
        "layout",
        "sections",
    )

    client: ClassVar[str]
    kind: ClassVar[str]
    variant: ClassVar[str]
    layout: ClassVar[Path]
    sections: ClassVar[Mapping[str, Section]]
    # which wording variant the sections read (see PromptContext.surface)
    surface: ClassVar[Optional[str]] = None
    # routing: the highest-priority prompt that matches wins, else the one default
    priority: ClassVar[int] = 0
    is_default: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("abstract"):
            return
        missing = [name for name in cls.REQUIRED if not hasattr(cls, name)]
        if missing:
            raise TypeError(f"{cls.__name__} is missing {', '.join(missing)}")
        registry.register(cls)

    @classmethod
    def matches(cls, ctx: PromptContext) -> bool:
        """Whether this prompt is the one for ``ctx``. A default prompt need not match."""
        return False

    def finish(self, text: str, ctx: PromptContext) -> str:
        """A last pass over the filled layout. Most prompts leave it as it is."""
        return text

    def render(self, ctx: PromptContext) -> RenderedPrompt:
        ctx = replace(ctx, surface=self.surface)
        values = {gap: section.render(ctx) for gap, section in self.sections.items()}
        text = Layout.read(self.layout).fill(values)
        return RenderedPrompt(self.finish(text, ctx), self.variant)

    @classmethod
    def problems(cls) -> Tuple[str, ...]:
        """What is wrong with this prompt's files, as messages. Checked at startup."""
        found = [p for section in cls.sections.values() for p in section.problems()]
        try:
            layout = Layout.read(cls.layout)
        except PromptTemplateError as exc:
            return (*found, f"{cls.variant}: {exc}")
        if layout.gaps != cls.sections.keys():
            found.append(
                f"{cls.variant}: layout gaps {sorted(layout.gaps)} but sections for "
                f"{sorted(cls.sections)}"
            )
        return tuple(found)
