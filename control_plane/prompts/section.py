"""Sections: the bricks a prompt is made of.

A prompt's layout has ``{{gaps}}``; each gap is filled by one ``Section`` object. A section
returns its finished text for a request, or ``""`` when it has nothing to say. Small
general-purpose sections live here; a client writes its own subclasses for anything that
needs its data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple

from control_plane.prompts.context import PromptContext
from control_plane.prompts.layout import Layout, PromptTemplateError


class Section(ABC):
    """One brick of a prompt."""

    @abstractmethod
    def render(self, ctx: PromptContext) -> str:
        """The finished text for this request, or ``""``."""

    def problems(self) -> Tuple[str, ...]:
        """What is wrong with this section's files, as messages. Checked at startup."""
        return ()


class Live(Section):
    """A value worked out in Python for each request (live data, a date, a name)."""

    def __init__(self, value: Callable[[PromptContext], object]):
        self._value = value

    def render(self, ctx: PromptContext) -> str:
        return f"{self._value(ctx)}"


class Wrap(Section):
    """Another section with fixed text around it, left out entirely when it is empty."""

    def __init__(self, inner: Section, before: str = "", after: str = ""):
        self._inner = inner
        self._before = before
        self._after = after

    def render(self, ctx: PromptContext) -> str:
        text = self._inner.render(ctx)
        return f"{self._before}{text}{self._after}" if text else ""

    def problems(self) -> Tuple[str, ...]:
        return self._inner.problems()


class FirstOf(Section):
    """The first of several sections that has something to say."""

    def __init__(self, *options: Section):
        self._options = options

    def render(self, ctx: PromptContext) -> str:
        for option in self._options:
            text = option.render(ctx)
            if text:
                return text
        return ""

    def problems(self) -> Tuple[str, ...]:
        return tuple(p for option in self._options for p in option.problems())


Condition = Callable[[PromptContext, Mapping[str, str]], bool]


class Part(Section):
    """A small piece of wording from its own markdown file, with gaps of its own.

    It renders only when ``when(ctx, values)`` holds; by default, when every one of its
    gaps has a value (a part with no gaps always renders).
    """

    def __init__(
        self,
        path: Path,
        gaps: Optional[Mapping[str, Section]] = None,
        when: Optional[Condition] = None,
    ):
        self.path = Path(path)
        self._gaps = dict(gaps or {})
        self._when = when

    def render(self, ctx: PromptContext) -> str:
        values = {name: section.render(ctx) for name, section in self._gaps.items()}
        shown = self._when(ctx, values) if self._when else all(values.values())
        return Layout.read(self.path).fill(values) if shown else ""

    def problems(self) -> Tuple[str, ...]:
        found = [p for section in self._gaps.values() for p in section.problems()]
        try:
            layout = Layout.read(self.path)
        except PromptTemplateError as exc:
            return (*found, str(exc))
        if layout.gaps != self._gaps.keys():
            found.append(
                f"{self.path.name}: gaps {sorted(layout.gaps)} but sections for "
                f"{sorted(self._gaps)}"
            )
        return tuple(found)


class Fill(Part):
    """A markdown file with gaps that always renders, even when some gaps are empty."""

    def __init__(self, path: Path, gaps: Optional[Mapping[str, Section]] = None):
        super().__init__(path, gaps, when=lambda ctx, values: True)
