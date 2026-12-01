"""A client's skills: ``<root>/<name>/SKILL.md`` files the agent loads on demand.

A skill is a block of instructions for one kind of task (a data layer, a report
family, a workflow). The system prompt lists each skill's name and one-line
description (``catalog``); the agent reads the full text only when a task needs
it (the ``load_skill`` builtin tool, or the deep agent's own skills support).
Keeping task detail in skills is what keeps the base prompt short.

``SKILL.md`` starts with a front matter block naming the skill::

    ---
    name: sales-reports
    description: How to answer sales, volume, trend and ranking questions.
    ---
    The instructions, which may hold {{gaps}}.

A gap is filled per session by a ``Section`` the pack hands the library
(``gaps``), so a skill can carry per-rep text (a schema scoped to what the
rep covers) and still live in a markdown file. ``when`` decides which skills a
session is offered (a tier, say); a skill not offered cannot be loaded.

Copied from ``libs/workflow/skill_loader.py`` (``SkillLoader``). Changes: one
folder level (``<name>/SKILL.md``, no category folder); the front matter
parser is kept, a skill needs both ``name`` (equal to its folder) and
``description``; ``{key}`` template vars became ``{{gap}}`` sections rendered
per request (``PromptContext``); skills are filtered per session (``when``);
problems are reported for the startup check instead of logged; no tenant
singleton, ``read_skill_file`` or ``CATALOG.md`` (a pack builds its library
in its own code); the catalog wording is core's (``catalog.md``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Tuple

from control_plane.prompts.context import PromptContext
from control_plane.prompts.layout import Layout
from control_plane.prompts.section import Section

CATALOG = Path(__file__).resolve().parent / "catalog.md"
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")

# Which skills one session is offered.
SkillFilter = Callable[["Skill", PromptContext], bool]


class SkillError(LookupError):
    """A skill that does not exist or is not offered to this session."""


@dataclass(frozen=True)
class Skill:
    """One ``SKILL.md``: its name, one-line description and instructions."""

    name: str
    description: str
    path: Path
    body: str

    @property
    def catalog_line(self) -> str:
        return f"- {self.name}: {self.description}"


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------

_FRONTMATTER_RE = re.compile(
    r"^---\s*\n(.*?)\n---\s*\n(.*)$",
    re.DOTALL,
)


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract the front matter (flat ``key: value`` lines) and return (metadata,
    body)."""
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}, content

    raw, body = match.group(1), match.group(2)
    metadata: dict = {}
    for raw_line in raw.split("\n"):
        line = raw_line.rstrip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        # Strip surrounding quotes
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        metadata[key.strip()] = value
    return metadata, body


def read_skill(path: Path) -> Skill:
    """The skill in ``path`` (a ``SKILL.md``); raises ``SkillError`` when its front
    matter is missing or wrong."""
    content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    metadata, body = _parse_frontmatter(content)
    name = metadata.get("name", "")
    description = metadata.get("description", "")
    folder = path.parent.name
    if name != folder or not _NAME.match(name):
        raise SkillError(
            f"{path}: front matter 'name' must be the folder name {folder!r}"
        )
    if not description:
        raise SkillError(f"{path}: front matter needs a 'description'")
    return Skill(name, description, path, body.strip("\n"))


# ---------------------------------------------------------------------------
# Skill discovery
# ---------------------------------------------------------------------------


class SkillLibrary:
    """A pack's skills folder: discovered once, filtered and rendered per session.

    ``gaps`` maps a skill name to the sections that fill its ``{{gaps}}``;
    ``when`` picks the skills a session is offered (default: all).
    """

    def __init__(
        self,
        root: Path,
        *,
        gaps: Optional[Mapping[str, Mapping[str, Section]]] = None,
        when: Optional[SkillFilter] = None,
    ) -> None:
        self.root = Path(root)
        self.gaps: Dict[str, Mapping[str, Section]] = dict(gaps or {})
        self.when = when
        self._skills: Optional[Dict[str, Skill]] = None

    def skills(self) -> Tuple[Skill, ...]:
        """Every skill under ``root``, by name."""
        if self._skills is None:
            found = (read_skill(p) for p in sorted(self.root.glob("*/SKILL.md")))
            self._skills = {skill.name: skill for skill in found}
        return tuple(self._skills.values())

    def available(self, ctx: PromptContext) -> Tuple[Skill, ...]:
        """The skills this session is offered."""
        return tuple(s for s in self.skills() if self.when is None or self.when(s, ctx))

    def get(self, name: str, ctx: PromptContext) -> Skill:
        """An offered skill by name; ``SkillError`` (naming the offered ones) else."""
        offered = {s.name: s for s in self.available(ctx)}
        if name not in offered:
            names = ", ".join(offered) or "none"
            raise SkillError(f"No skill named {name!r}. Available skills: {names}.")
        return offered[name]

    def render(self, name: str, ctx: PromptContext) -> str:
        """The skill's instructions for this session, gaps filled."""
        skill = self.get(name, ctx)
        values = {gap: s.render(ctx) for gap, s in self.gaps.get(name, {}).items()}
        return Layout(skill.path, skill.body).fill(values)

    def files(self, ctx: PromptContext) -> Dict[str, str]:
        """Every offered skill as a full ``SKILL.md`` (front matter included), by
        name: what a runtime with its own skills support reads."""
        return {
            s.name: f"---\nname: {s.name}\ndescription: {s.description}\n---\n\n"
            f"{self.render(s.name, ctx)}\n"
            for s in self.available(ctx)
        }

    def catalog(self, ctx: PromptContext) -> str:
        """The prompt's list of offered skills, ``""`` when there are none."""
        offered = self.available(ctx)
        if not offered:
            return ""
        lines = "\n".join(s.catalog_line for s in offered)
        return Layout.read(CATALOG).fill({"skills": lines})

    def problems(self) -> Tuple[str, ...]:
        """What is wrong with the skill files, as messages. Checked at startup."""
        try:
            skills = self.skills()
        except (SkillError, OSError) as exc:
            return (str(exc),)
        found = []
        for name in self.gaps.keys() - {s.name for s in skills}:
            found.append(f"{self.root}: gaps for unknown skill {name!r}")
        for skill in skills:
            gaps = Layout(skill.path, skill.body).gaps
            given = self.gaps.get(skill.name, {})
            if gaps != given.keys():
                found.append(
                    f"{skill.path}: gaps {sorted(gaps)} but sections for "
                    f"{sorted(given)}"
                )
            for section in given.values():
                found.extend(section.problems())
        return tuple(found)


__all__ = [
    "CATALOG",
    "Skill",
    "SkillError",
    "SkillFilter",
    "SkillLibrary",
    "read_skill",
]
