"""Tools as immutable, content-addressed versions in a lifecycle state machine.

- ``ToolVersion`` is never edited. Its ``hash`` is the SHA-256 of its content
  (everything but the number and the time), checked on construction, so a
  tampered or corrupt version cannot exist.
- ``VersionStatus`` is the lifecycle. ``TRANSITIONS`` is the whole table; any
  other move raises ``IllegalTransition``.
- ``ToolRecord`` is the projection of one tool name's events: its versions with
  their statuses. At most one version is ``ACTIVE``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from enum import StrEnum
from typing import Any, Iterable, Mapping, Optional

from control_plane.agent.adaptive.domain.capability import (
    Capability,
    parse_capabilities,
)
from control_plane.agent.adaptive.domain.checks import validate_expect
from control_plane.agent.adaptive.domain.errors import (
    HashMismatch,
    IllegalTransition,
    IntegrityError,
    InvalidName,
    InvalidRequest,
    VersionNotFound,
)
from control_plane.agent.adaptive.domain.io import IoDecl
from control_plane.agent.adaptive.domain.schema import canonical_json, validate_schema
from control_plane.agent.adaptive.domain.scope import Scope

HASH_FORMAT = 1
#: Matched with ``fullmatch``: ``$`` would accept a trailing newline, which
#: poisons the tool name the provider API receives.
NAME = re.compile(r"[a-z][a-z0-9_]{2,47}")

#: Size budgets. A tool's description and schema are re-sent to the model on
#: every round and its tests are stored forever, so none of them is unbounded.
MAX_DESCRIPTION_CHARS = 1_000
MAX_SCHEMA_CHARS = 6_000
MAX_TEST_CHARS = 6_000
MAX_TESTS_SUBMITTED = 50


def validate_name(name: Any, reserved: Iterable[str] = ()) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise InvalidName(
            f"{name!r} is not a valid tool name",
            hint="3-48 chars: lowercase letters, digits, underscores; start with a letter",
        )
    if name in set(reserved):
        raise InvalidName(
            f"{name!r} is reserved", hint="pick a different, more specific name"
        )
    return name


# ---------- declared tests ----------


@dataclasses.dataclass(frozen=True)
class ToolTest:
    """One declared check: run with ``args`` (and ``ctx``), expect ``expect``."""

    __test__ = False  # not a pytest class

    name: str
    args_json: str
    expect_json: str
    ctx_json: str = "{}"

    @classmethod
    def build(
        cls,
        name: str,
        args: Mapping[str, Any],
        expect: Mapping[str, Any],
        ctx: Optional[Mapping[str, Any]] = None,
    ) -> ToolTest:
        if not isinstance(name, str) or not name.strip():
            raise InvalidRequest("a test needs a non-empty name")
        if not isinstance(args, dict) or not isinstance(ctx or {}, dict):
            raise InvalidRequest(
                f"test {name!r}: args and ctx must be objects",
                hint='send objects, not JSON text: "args": {"n": 1}',
            )
        problems = validate_expect(expect)
        if problems:
            raise InvalidRequest(
                f"test {name!r}: " + "; ".join(problems),
                hint='expect is an object with one or more of: {"context": "exact '
                'text"}, {"contains": "text" or ["a", "b"]}, {"not_contains": "text"}, '
                '{"extra_kwargs": {"key": value}}',
            )
        try:
            test = cls(
                name.strip()[:120],
                canonical_json(args),
                canonical_json(expect),
                canonical_json(ctx or {}),
            )
        except (TypeError, ValueError) as error:
            raise InvalidRequest(f"test {name!r} is not JSON: {error}") from error
        size = len(test.args_json) + len(test.expect_json) + len(test.ctx_json)
        if size > MAX_TEST_CHARS:
            raise InvalidRequest(
                f"test {name!r} is {size} chars; the limit is {MAX_TEST_CHARS}",
                hint="a declared test is a small known-answer check",
            )
        return test

    @classmethod
    def from_raw(cls, raw: Any) -> ToolTest:
        if not isinstance(raw, dict):
            raise InvalidRequest(
                "each test must be an object {name, args, expect}",
                hint='e.g. {"name": "adds", "args": {"a": 1}, "expect": {"contains": "2"}}',
            )
        unknown = set(raw) - {"name", "args", "expect", "ctx"}
        if unknown:
            raise InvalidRequest(
                f"test has unknown fields {sorted(unknown)}",
                hint="a test is {name, args, expect, ctx?}",
            )
        return cls.build(
            raw.get("name", ""), raw.get("args", {}), raw.get("expect"), raw.get("ctx")
        )

    @property
    def args(self) -> dict[str, Any]:
        return json.loads(self.args_json)

    @property
    def expect(self) -> dict[str, Any]:
        return json.loads(self.expect_json)

    @property
    def ctx(self) -> dict[str, Any]:
        return json.loads(self.ctx_json)

    def to_dict(self) -> dict[str, Any]:
        body = {"name": self.name, "args": self.args, "expect": self.expect}
        if self.ctx:
            body["ctx"] = self.ctx
        return body


# ---------- versions ----------


def _payload(
    name: str,
    description: str,
    code: str,
    schema_json: str,
    needs: tuple[str, ...],
    capabilities: tuple[str, ...],
    tests: tuple[ToolTest, ...],
    io_json: str = "{}",
) -> str:
    body = {
        "format": HASH_FORMAT,
        "name": name,
        "description": description,
        "code": code,
        "args_schema": json.loads(schema_json),
        "needs": list(needs),
        "capabilities": list(capabilities),
        "tests": [t.to_dict() for t in tests],
    }
    if io_json != "{}":  # an external tool's declaration is part of what is approved
        body["io"] = json.loads(io_json)
    return canonical_json(body)


def content_hash(
    name: str,
    description: str,
    code: str,
    schema_json: str,
    needs: tuple[str, ...],
    capabilities: tuple[str, ...],
    tests: tuple[ToolTest, ...],
    io_json: str = "{}",
) -> str:
    payload = _payload(
        name, description, code, schema_json, needs, capabilities, tests, io_json
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class ToolVersion:
    """One immutable version. Build with ``ToolVersion.build``."""

    name: str
    number: int
    description: str
    code: str
    args_schema_json: str
    needs: tuple[str, ...]
    capabilities: tuple[str, ...]
    tests: tuple[ToolTest, ...]
    hash: str
    parent_hash: str = ""
    created_at_ms: int = 0
    #: Canonical JSON of the external-access declaration (``domain/io.py``);
    #: ``"{}"`` for a tool with none (and then the hash is unchanged).
    io_json: str = "{}"

    def __post_init__(self) -> None:
        expected = content_hash(
            self.name,
            self.description,
            self.code,
            self.args_schema_json,
            self.needs,
            self.capabilities,
            self.tests,
            self.io_json,
        )
        if self.hash != expected:
            raise HashMismatch(
                f"version {self.number} of {self.name!r} does not match its hash",
                hint="stored content was changed or corrupted; it is refused",
            )

    @classmethod
    def build(
        cls,
        *,
        name: str,
        number: int,
        description: str,
        code: str,
        args_schema: Mapping[str, Any],
        needs: Iterable[str] = (),
        capabilities: Iterable[str] = (),
        tests: Iterable[ToolTest] = (),
        parent_hash: str = "",
        created_at_ms: int = 0,
        io: Optional[Mapping[str, Any]] = None,
    ) -> ToolVersion:
        problems = validate_schema(args_schema)
        if problems:
            raise InvalidRequest(
                "args_schema is invalid: " + "; ".join(problems),
                hint='e.g. {"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}',
            )
        if not isinstance(description, str) or not description.strip():
            raise InvalidRequest("description must be a non-empty string")
        if len(description.strip()) > MAX_DESCRIPTION_CHARS:
            raise InvalidRequest(
                f"description is {len(description.strip())} chars; the limit is "
                f"{MAX_DESCRIPTION_CHARS}",
                hint="one or two sentences: what it does and when to use it",
            )
        if not isinstance(code, str) or not code.strip():
            raise InvalidRequest("code must be a non-empty string")
        need_list = tuple(sorted({str(n) for n in needs}))
        caps = tuple(c.value for c in parse_capabilities(capabilities))
        schema_json = canonical_json(args_schema)
        if len(schema_json) > MAX_SCHEMA_CHARS:
            raise InvalidRequest(
                f"args_schema is {len(schema_json)} chars; the limit is {MAX_SCHEMA_CHARS}",
                hint="fewer properties, shorter descriptions, smaller enums",
            )
        test_tuple = tuple(tests)
        io_json = IoDecl.parse(io).canonical()
        return cls(
            name=name,
            number=number,
            description=description.strip(),
            code=code,
            args_schema_json=schema_json,
            needs=need_list,
            capabilities=caps,
            tests=test_tuple,
            hash=content_hash(
                name,
                description.strip(),
                code,
                schema_json,
                need_list,
                caps,
                test_tuple,
                io_json,
            ),
            parent_hash=parent_hash,
            created_at_ms=created_at_ms,
            io_json=io_json,
        )

    @property
    def args_schema(self) -> dict[str, Any]:
        return json.loads(self.args_schema_json)

    @property
    def io(self) -> IoDecl:
        return IoDecl.parse(json.loads(self.io_json))

    @property
    def capability_set(self) -> frozenset[Capability]:
        return frozenset(Capability(c) for c in self.capabilities)

    @property
    def summary(self) -> str:
        """The description's first line, clipped (for catalogs)."""
        first = self.description.splitlines()[0]
        return first if len(first) <= 120 else first[:117] + "..."

    def to_dict(self) -> dict[str, Any]:
        body = {
            "name": self.name,
            "number": self.number,
            "description": self.description,
            "code": self.code,
            "args_schema": self.args_schema,
            "needs": list(self.needs),
            "capabilities": list(self.capabilities),
            "tests": [t.to_dict() for t in self.tests],
            "hash": self.hash,
            "parent_hash": self.parent_hash,
            "created_at_ms": self.created_at_ms,
        }
        if self.io_json != "{}":
            body["io"] = json.loads(self.io_json)
        return body

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolVersion:
        """Rebuild a stored version; raises ``IntegrityError`` on a bad hash."""
        try:
            return cls(
                name=data["name"],
                number=int(data["number"]),
                description=data["description"],
                code=data["code"],
                args_schema_json=canonical_json(data["args_schema"]),
                needs=tuple(data["needs"]),
                capabilities=tuple(data["capabilities"]),
                tests=tuple(ToolTest.from_raw(t) for t in data["tests"]),
                hash=data["hash"],
                parent_hash=data.get("parent_hash", ""),
                created_at_ms=int(data.get("created_at_ms", 0)),
                io_json=IoDecl.parse(data.get("io")).canonical(),
            )
        except (KeyError, TypeError, ValueError, InvalidRequest) as error:
            raise IntegrityError(f"stored version is malformed: {error}") from error


# ---------- lifecycle ----------


class VersionStatus(StrEnum):
    #: Written, gate not passed yet.
    DRAFT = "draft"
    #: Passed the gate, not serving.
    TESTED = "tested"
    #: Serving: the model can call it.
    ACTIVE = "active"
    #: Was active, replaced by a newer version (can be rolled back to).
    DEPRECATED = "deprecated"
    #: Passed everything but waits for a human approval bound to its hash
    #: (risky capabilities). Not serving; an edit or a denial ends it.
    PENDING = "pending_approval"
    #: Failed the gate. Terminal; kept for history.
    REJECTED = "rejected"
    #: Was active when the tool was deleted (soft).
    DELETED = "deleted"


S = VersionStatus
TRANSITIONS: dict[VersionStatus, frozenset[VersionStatus]] = {
    S.DRAFT: frozenset({S.TESTED, S.REJECTED, S.PENDING}),
    S.PENDING: frozenset({S.TESTED, S.REJECTED}),
    S.TESTED: frozenset({S.ACTIVE}),
    S.ACTIVE: frozenset({S.DEPRECATED, S.DELETED}),
    S.DEPRECATED: frozenset({S.ACTIVE}),
    S.DELETED: frozenset({S.ACTIVE}),
    S.REJECTED: frozenset(),
}
#: Statuses a rollback may target (they passed the gate once).
ROLLBACK_TARGETS = frozenset({S.TESTED, S.DEPRECATED, S.DELETED})


class ToolState(StrEnum):
    ACTIVE = "active"
    DELETED = "deleted"
    #: No version has passed the gate (yet).
    INACTIVE = "inactive"


@dataclasses.dataclass(frozen=True)
class VersionEntry:
    version: ToolVersion
    status: VersionStatus = VersionStatus.DRAFT
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class ToolRecord:
    """All versions of one tool in one scope, with their statuses."""

    scope: Scope
    name: str
    entries: tuple[VersionEntry, ...] = ()
    #: Version numbers in the order they became active (for rollback).
    activations: tuple[int, ...] = ()

    @property
    def next_number(self) -> int:
        return len(self.entries) + 1

    @property
    def active(self) -> Optional[ToolVersion]:
        for entry in self.entries:
            if entry.status is VersionStatus.ACTIVE:
                return entry.version
        return None

    @property
    def state(self) -> ToolState:
        if self.active is not None:
            return ToolState.ACTIVE
        if any(e.status is VersionStatus.DELETED for e in self.entries):
            return ToolState.DELETED
        return ToolState.INACTIVE

    @property
    def latest(self) -> ToolVersion:
        return self.entries[-1].version

    def entry(self, number: int) -> VersionEntry:
        if not isinstance(number, int) or not 1 <= number <= len(self.entries):
            raise VersionNotFound(
                f"{self.name!r} has no version {number}",
                hint=f"versions: 1..{len(self.entries)}; see tool(op='read')",
            )
        return self.entries[number - 1]

    def previous_activation(self) -> Optional[int]:
        """The version that was active before the current (or last) one."""
        current = self.active.number if self.active else None
        for number in reversed(self.activations):
            if number != current and self.entry(number).status in ROLLBACK_TARGETS:
                return number
        return None

    # ---- pure moves (each returns a new record) ----

    def with_version(self, version: ToolVersion) -> ToolRecord:
        if version.number != self.next_number or version.name != self.name:
            raise IllegalTransition(
                f"version {version.number} of {version.name!r} does not follow "
                f"{len(self.entries)} existing versions"
            )
        return dataclasses.replace(self, entries=(*self.entries, VersionEntry(version)))

    def transition(
        self, number: int, to: VersionStatus, reason: str = ""
    ) -> ToolRecord:
        entry = self.entry(number)
        if to not in TRANSITIONS[entry.status]:
            raise IllegalTransition(
                f"{self.name!r} v{number} cannot go {entry.status} -> {to}",
                hint=f"from {entry.status} it may only go to "
                f"{sorted(TRANSITIONS[entry.status]) or 'nowhere'}",
            )
        if to is VersionStatus.ACTIVE and self.active is not None:
            raise IllegalTransition(
                f"{self.name!r} already has active version {self.active.number}",
                hint="deprecate the active version first",
            )
        entries = list(self.entries)
        entries[number - 1] = VersionEntry(entry.version, to, reason)
        activations = self.activations + ((number,) if to is S.ACTIVE else ())
        return dataclasses.replace(
            self, entries=tuple(entries), activations=activations
        )


__all__ = [
    "HASH_FORMAT",
    "ROLLBACK_TARGETS",
    "TRANSITIONS",
    "ToolRecord",
    "ToolState",
    "ToolTest",
    "ToolVersion",
    "VersionEntry",
    "VersionStatus",
    "content_hash",
    "validate_name",
]
