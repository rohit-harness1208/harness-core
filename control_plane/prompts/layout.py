"""Prompt wording kept in markdown files: layouts.

A layout is a prompt's fixed wording with ``{{gaps}}`` that sections fill. Only
``{{name}}`` is a gap; any other brace (a Liquid tag, a JSON example) is left exactly as
written. A layout holds words and gaps only, never logic.

A file's final newline is not part of its text, so a file says exactly what the model
reads. A layout may open with a ``---`` front matter block (a note for whoever edits it),
which is never sent.

Many short snippets can share one file, each under its own label line
``<!-- section: name -->``, read as ``file.md#name``. A section's text is the lines up to
the next label (a section that must end with a newline ends with an empty line).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, Mapping, Optional

GAP = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}")
SECTION_LABEL = re.compile(r"^<!-- section: ([a-z0-9_]+) -->$")


class PromptTemplateError(ValueError):
    """A layout and the values given for it do not match. Always names the file."""


def gaps_in(text: str) -> FrozenSet[str]:
    """The ``{{name}}`` gaps in ``text``."""
    return frozenset(GAP.findall(text))


class Layout:
    """A prompt's fixed wording with ``{{gaps}}``, read from one markdown file."""

    def __init__(self, path: Path, text: str):
        self.path = path
        self.text = text
        self.gaps = gaps_in(text)

    @classmethod
    def read(cls, path: Path) -> "Layout":
        return _read_layout(Path(path))

    def fill(self, values: Mapping[str, str]) -> str:
        """The layout with every gap filled. Values are inserted as they are and never
        read again as a layout, so a value containing ``{{x}}`` stays literal."""
        missing = sorted(self.gaps - values.keys())
        unused = sorted(values.keys() - self.gaps)
        if missing or unused:
            raise PromptTemplateError(
                f"{self.path.name}: missing values {missing}, unused values {unused}"
            )
        return GAP.sub(lambda m: values[m.group(1)], self.text)


@lru_cache(maxsize=None)
def _read_layout(path: Path) -> Layout:
    file, _, section = path.name.partition("#")
    if section:
        sections = _read_sections(path.with_name(file))
        if section not in sections:
            raise PromptTemplateError(f"{file}: no section {section!r}")
        return Layout(path, sections[section])
    if not path.is_file():
        raise PromptTemplateError(f"{path} is not a file")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end == -1:
            raise PromptTemplateError(f"{path.name}: front matter is not closed")
        text = text[end + len("\n---\n") :]
    if text.endswith("\n"):
        text = text[:-1]
    return Layout(path, text)


@lru_cache(maxsize=None)
def _read_sections(path: Path) -> Mapping[str, str]:
    """Every ``<!-- section: name -->`` in a file, by name."""
    whole = _read_layout(path).text
    sections: dict = {}
    name: Optional[str] = None
    lines: list = []
    for line in whole.split("\n"):
        label = SECTION_LABEL.match(line)
        if label:
            if name is not None:
                sections[name] = "\n".join(lines)
            name, lines = label.group(1), []
            if name in sections:
                raise PromptTemplateError(f"{path.name}: section {name!r} twice")
        elif line.startswith("<!--") and "section" in line:
            raise PromptTemplateError(f"{path.name}: broken section label {line!r}")
        elif name is None:
            if line.strip():
                raise PromptTemplateError(
                    f"{path.name}: text before the first section label: {line!r}"
                )
        else:
            lines.append(line)
    if name is not None:
        sections[name] = "\n".join(lines)
    return sections
