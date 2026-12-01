"""Skills: markdown knowledge as immutable, content-addressed versions.

A skill is a ``SKILL.md`` (frontmatter + sections). Like a tool version it is
never edited: ``SkillVersion.hash`` covers everything an approver reads, and
``SkillRecord`` is the projection of one skill's events through the lifecycle
table below. At most one version is ``active``; a candidate is invisible to
the agent until the gate (or a person) promotes it.

Sections are the unit of loading: a long body is indexed by its headings and
the agent loads only the sections the task needs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import unicodedata
from enum import StrEnum
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import (
    HashMismatch,
    IllegalTransition,
    InvalidName,
    InvalidRequest,
    VersionNotFound,
)
from control_plane.agent.adaptive.domain.schema import canonical_json

HASH_FORMAT = 1
NAME = re.compile(r"^[a-z][a-z0-9-]{2,47}$")
MAX_DESCRIPTION = 300
MAX_WHEN = 300
MAX_BODY = 12_000
MAX_TAGS = 8
MAX_TAG = 40
#: ceiling of one skill's text inside any prompt (chars)
MAX_PROMPT_BODY = 6_000


def _is_break(ch: str) -> bool:
    """A character that can start a new line or hide text: whitespace, controls,
    format characters (zero-width, bidi), line and paragraph separators."""
    return ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp")


def one_line(text: str, limit: int) -> str:
    """Single-line, normalized, bounded text: every break or control character
    becomes one space, runs collapse, ends are trimmed (F-21: a header can no
    longer forge a section of the prompt it is placed in)."""
    flat = "".join(" " if _is_break(ch) else ch for ch in str(text))
    flat = " ".join(flat.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "\u2026"


def clean_text(text: str) -> str:
    """Body text without control or invisible format characters (newlines and
    tabs stay; CR and the unicode line separators become newlines)."""
    out = []
    for ch in str(text):
        if ch in "\n\t":
            out.append(ch)
        elif ch in "\r\u2028\u2029\x85":
            out.append("\n")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            out.append(ch)
    return "".join(out)


_FENCE_WORDS = ("beginskilldata", "endskilldata")


def data_block(label: str, text: str, limit: int = MAX_PROMPT_BODY) -> str:
    """Untrusted skill text as a delimited block that cannot be closed from the
    inside: the closing line carries a 96-bit digest of the (cleaned, bounded)
    text it closes, which the text cannot contain; lines imitating a fence are
    marked, controls are removed and the size is bounded (F-20)."""
    lines = []
    for line in clean_text(text)[:limit].split("\n"):
        squashed = "".join(c for c in line.casefold() if c.isalnum())
        if squashed.startswith(_FENCE_WORDS):
            line = f"[escaped] {line}"
        lines.append(line)
    body = "\n".join(lines)
    nonce = hashlib.sha256(body.encode("utf-8")).hexdigest()[:24]
    return (
        f"=== BEGIN SKILL DATA {one_line(label, 80)} {nonce} ===\n{body}\n"
        f"=== END SKILL DATA {nonce} ==="
    )


def validate_skill_name(name: Any) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise InvalidName(
            f"{name!r} is not a valid skill name",
            hint="3-48 chars: lowercase letters, digits, hyphens; start with a letter",
        )
    return name


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ---------- SKILL.md ----------


@dataclasses.dataclass(frozen=True)
class SkillDoc:
    """What a parsed ``SKILL.md`` says."""

    name: str
    description: str
    when_to_use: str
    tags: tuple[str, ...]
    body: str
    extra: Mapping[str, str] = dataclasses.field(default_factory=dict)


def _split_list(value: str) -> list[str]:
    inner = value.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    return [p.strip().strip("'\"") for p in inner.split(",") if p.strip()]


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """``(fields, body)`` of a ``---`` delimited frontmatter block. Supports
    ``key: value``, ``key: [a, b]`` and ``key:`` + ``- item`` lines (the subset
    skills need; no nesting)."""
    text = text.replace("\r\n", "\n").lstrip("﻿")
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        raise InvalidRequest("the SKILL.md frontmatter is not closed with ---")
    block, body = text[4:end], text[end + 4 :].lstrip("\n")
    fields: dict[str, Any] = {}
    key: Optional[str] = None
    for line in block.split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.lstrip().startswith("- ") and key is not None:
            fields.setdefault(key, [])
            if isinstance(fields[key], list):
                fields[key].append(line.lstrip()[2:].strip().strip("'\""))
            continue
        if ":" not in line:
            raise InvalidRequest(f"cannot read frontmatter line {line!r}")
        name, _, value = line.partition(":")
        key = name.strip()
        value = value.strip()
        if value.startswith("["):
            fields[key] = _split_list(value)
        elif value == "":
            fields[key] = []
        else:
            fields[key] = value.strip("'\"")
    return fields, body


def parse_skill_md(text: str) -> SkillDoc:
    fields, body = parse_frontmatter(text)
    tags = fields.get("tags", [])
    if isinstance(tags, str):
        tags = _split_list(tags)
    known = {"name", "description", "when_to_use", "tags"}
    return SkillDoc(
        name=str(fields.get("name", "")),
        description=str(fields.get("description", "")),
        when_to_use=str(fields.get("when_to_use", "")),
        tags=tuple(str(t) for t in tags),
        body=body.strip(),
        extra={k: str(v) for k, v in fields.items() if k not in known},
    )


def render_skill_md(version: SkillVersion) -> str:
    tags = ", ".join(one_line(t, MAX_TAG) for t in version.tags)
    return (
        f"---\nname: {version.name}\ndescription: {one_line(version.description, MAX_DESCRIPTION)}\n"
        f"when_to_use: {one_line(version.when_to_use, MAX_WHEN)}\ntags: [{tags}]\n---\n"
        f"{version.body}\n"
    )


# ---------- sections ----------

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclasses.dataclass(frozen=True)
class Section:
    id: str
    title: str
    text: str
    tokens: int


@dataclasses.dataclass(frozen=True)
class ParsedBody:
    preamble: str
    sections: tuple[Section, ...]
    tokens: int


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def parse_sections(body: str) -> ParsedBody:
    """Split at the shallowest heading level that occurs at least twice (else
    the shallowest present); a lone top title stays in the preamble. Fenced
    code is never read for headings."""
    lines = body.replace("\r\n", "\n").split("\n")
    heads: list[tuple[int, int, str]] = []
    in_fence = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        found = _HEADING.match(line)
        if found:
            heads.append((index, len(found.group(1)), found.group(2).strip()))
    counts: dict[int, int] = {}
    for _, level, _ in heads:
        counts[level] = counts.get(level, 0) + 1
    levels = sorted(counts)
    split = next(
        (lv for lv in levels if counts[lv] >= 2), levels[0] if levels else None
    )
    if split is None:
        return ParsedBody(body.strip(), (), approx_tokens(body))
    cuts = [h for h in heads if h[1] == split]
    preamble = "\n".join(lines[: cuts[0][0]]).strip()
    used: set[str] = set()
    sections: list[Section] = []
    for k, (line_no, _, title) in enumerate(cuts):
        end = cuts[k + 1][0] if k + 1 < len(cuts) else len(lines)
        text = "\n".join(lines[line_no:end]).strip()
        base = slug(title) or f"section-{k + 1}"
        sid, n = base, 2
        while sid in used:
            sid, n = f"{base}-{n}", n + 1
        used.add(sid)
        sections.append(Section(sid, title, text, approx_tokens(text)))
    return ParsedBody(preamble, tuple(sections), approx_tokens(body))


def render_outline(parsed: ParsedBody, loaded: frozenset[str] = frozenset()) -> str:
    if not parsed.sections:
        return "(no sections: the whole body is the preamble)"
    return "\n".join(
        f"- {s.id}{' [loaded]' if s.id in loaded else ''}: {s.title} (~{s.tokens} tokens)"
        for s in parsed.sections
    )


# ---------- versions ----------


@dataclasses.dataclass(frozen=True)
class SkillVersion:
    """One immutable version. ``hash`` is checked on construction. ``probes``
    are the evidence citations the skill's claims rest on (they are hashed:
    approving a skill approves exactly its evidence)."""

    name: str
    number: int
    description: str
    when_to_use: str
    tags: tuple[str, ...]
    body: str
    probes: tuple[Mapping[str, Any], ...] = ()
    hash: str = ""

    def __post_init__(self) -> None:
        validate_skill_name(self.name)
        if not self.description.strip():
            raise InvalidRequest("a skill needs a description")
        if len(self.description) > MAX_DESCRIPTION:
            raise InvalidRequest(
                f"description is {len(self.description)} chars (max {MAX_DESCRIPTION})"
            )
        for field, limit in (
            ("description", MAX_DESCRIPTION),
            ("when_to_use", MAX_WHEN),
        ):
            value = getattr(self, field)
            if value != one_line(value, 10**6) or len(value) > limit:
                raise InvalidRequest(
                    f"{field} must be one normalized line of at most {limit} chars"
                )
        if any(t != one_line(t, MAX_TAG) or not t for t in self.tags):
            raise InvalidRequest(f"tags are single short words (max {MAX_TAG} chars)")
        if not self.body.strip():
            raise InvalidRequest("a skill needs a body")
        if len(self.body) > MAX_BODY:
            raise InvalidRequest(f"body is {len(self.body)} chars (max {MAX_BODY})")
        if len(self.tags) > MAX_TAGS:
            raise InvalidRequest(f"at most {MAX_TAGS} tags")
        computed = content_hash(self)
        if not self.hash:
            object.__setattr__(self, "hash", computed)
        elif self.hash != computed:
            raise HashMismatch(
                f"skill {self.name!r} v{self.number} does not match its hash"
            )

    @property
    def parsed(self) -> ParsedBody:
        return parse_sections(self.body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "number": self.number,
            "description": self.description,
            "when_to_use": self.when_to_use,
            "tags": list(self.tags),
            "body": self.body,
            "probes": [dict(p) for p in self.probes],
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillVersion:
        return cls(
            name=data["name"],
            number=int(data["number"]),
            description=data["description"],
            when_to_use=data.get("when_to_use", ""),
            tags=tuple(data.get("tags", ())),
            body=data["body"],
            probes=tuple(dict(p) for p in data.get("probes", ())),
            hash=data.get("hash", ""),
        )


def content_hash(version: SkillVersion) -> str:
    text = canonical_json(
        {
            "v": HASH_FORMAT,
            "name": version.name,
            "description": version.description,
            "when_to_use": version.when_to_use,
            "tags": list(version.tags),
            "body": version.body,
            "probes": [dict(p) for p in version.probes],
        }
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- lifecycle ----------


class SkillState(StrEnum):
    CANDIDATE = "candidate"
    NEEDS_REVIEW = "needs_review"
    ACTIVE = "active"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


S = SkillState
TRANSITIONS: Mapping[SkillState, frozenset[SkillState]] = {
    S.CANDIDATE: frozenset({S.NEEDS_REVIEW, S.ACTIVE, S.REJECTED}),
    S.NEEDS_REVIEW: frozenset({S.ACTIVE, S.REJECTED}),
    S.ACTIVE: frozenset({S.DEPRECATED, S.ARCHIVED}),
    S.DEPRECATED: frozenset({S.ACTIVE}),
    S.ARCHIVED: frozenset({S.ACTIVE}),
    S.REJECTED: frozenset(),
}


#: paired savings kept per skill version
MAX_SAVINGS = 30


@dataclasses.dataclass(frozen=True)
class Outcomes:
    """Code-owned counters: only the outcome events move them."""

    used: int = 0
    helpful: int = 0
    harmful: int = 0
    #: paired counterfactual savings (share of model rounds saved against the
    #: same requests without the skill), newest last, bounded
    savings: tuple[float, ...] = ()

    @property
    def failure_rate(self) -> float:
        return self.harmful / self.used if self.used else 0.0


@dataclasses.dataclass(frozen=True)
class SkillEntry:
    version: SkillVersion
    state: SkillState = S.CANDIDATE
    reason: str = ""
    by: str = ""
    provenance: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    gate: Optional[Mapping[str, Any]] = None
    outcomes: Outcomes = Outcomes()


@dataclasses.dataclass(frozen=True)
class SkillRecord:
    name: str
    entries: tuple[SkillEntry, ...] = ()

    @property
    def next_number(self) -> int:
        return len(self.entries) + 1

    @property
    def active(self) -> Optional[SkillVersion]:
        for entry in self.entries:
            if entry.state is S.ACTIVE:
                return entry.version
        return None

    @property
    def active_entry(self) -> Optional[SkillEntry]:
        return next((e for e in self.entries if e.state is S.ACTIVE), None)

    def entry(self, number: int) -> SkillEntry:
        if not 1 <= number <= len(self.entries):
            raise VersionNotFound(f"skill {self.name!r} has no version {number}")
        return self.entries[number - 1]

    def _replace(self, number: int, **changes: Any) -> SkillRecord:
        entries = list(self.entries)
        entries[number - 1] = dataclasses.replace(self.entry(number), **changes)
        return dataclasses.replace(self, entries=tuple(entries))

    def with_version(
        self, version: SkillVersion, by: str, provenance: Mapping[str, Any]
    ) -> SkillRecord:
        if version.number != self.next_number or version.name != self.name:
            raise IllegalTransition(
                f"version {version.number} of skill {version.name!r} does not follow "
                f"{len(self.entries)} existing versions"
            )
        entry = SkillEntry(version, S.CANDIDATE, "", by, dict(provenance))
        return dataclasses.replace(self, entries=(*self.entries, entry))

    def transition(self, number: int, to: SkillState, reason: str = "") -> SkillRecord:
        entry = self.entry(number)
        if to not in TRANSITIONS[entry.state]:
            raise IllegalTransition(
                f"skill {self.name!r} v{number} cannot go {entry.state} -> {to}",
                hint=f"from {entry.state} it may only go to "
                f"{sorted(TRANSITIONS[entry.state]) or 'nowhere'}",
            )
        if to is S.ACTIVE and self.active is not None:
            raise IllegalTransition(
                f"skill {self.name!r} already has active version {self.active.number}",
                hint="deprecate the active version first",
            )
        return self._replace(number, state=to, reason=reason)

    def with_gate(self, number: int, gate: Mapping[str, Any]) -> SkillRecord:
        return self._replace(number, gate=dict(gate))

    def with_outcome(
        self, number: int, helpful: bool, saving: Optional[float] = None
    ) -> SkillRecord:
        o = self.entry(number).outcomes
        savings = o.savings if saving is None else (*o.savings, saving)[-MAX_SAVINGS:]
        return self._replace(
            number,
            outcomes=Outcomes(
                o.used + 1,
                o.helpful + (1 if helpful else 0),
                o.harmful + (0 if helpful else 1),
                savings,
            ),
        )


__all__ = [
    "HASH_FORMAT",
    "MAX_BODY",
    "NAME",
    "Outcomes",
    "ParsedBody",
    "Section",
    "SkillDoc",
    "SkillEntry",
    "SkillRecord",
    "SkillState",
    "SkillVersion",
    "TRANSITIONS",
    "approx_tokens",
    "content_hash",
    "parse_frontmatter",
    "parse_sections",
    "parse_skill_md",
    "render_outline",
    "render_skill_md",
    "slug",
    "validate_skill_name",
]
