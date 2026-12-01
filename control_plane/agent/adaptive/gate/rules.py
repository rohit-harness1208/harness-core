"""The static gate's rules, as data (one place to read, tighten and test)."""

from __future__ import annotations

import dataclasses
import re

from control_plane.agent.adaptive.domain.surface import (
    FORBIDDEN_ATTRS,
    PRIVATE_OK,
    STDLIB_PURE,
)

FORBIDDEN_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "input", "breakpoint", "exit", "quit",
        "help", "globals", "locals", "vars", "getattr", "setattr", "delattr",
        "memoryview", "__import__", "__builtins__",
    }
)  # fmt: skip
#: ``{0.attr}`` / ``{0[key]}`` inside a literal format string.
FORMAT_ACCESS = re.compile(r"\{[^{}]*[.\[]")
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "password_literal",
        re.compile(
            r"""(?i)\b(?:password|passwd|secret|api[_-]?key|token)\b\s*[=:]\s*["'][^"'\s]{6,}["']"""
        ),
    ),
)
TOP_LEVEL_ALLOWED = (
    "Import", "ImportFrom", "FunctionDef", "ClassDef", "Assign", "AnnAssign",
)  # fmt: skip


@dataclasses.dataclass(frozen=True)
class StaticRules:
    allowed_imports: frozenset[str] = STDLIB_PURE
    forbidden_names: frozenset[str] = FORBIDDEN_NAMES
    forbidden_attrs: frozenset[str] = FORBIDDEN_ATTRS
    max_code_chars: int = 20_000
    max_lines: int = 400
    max_nodes: int = 6_000
    max_tests: int = 12


DEFAULT_RULES = StaticRules()

__all__ = [
    "DEFAULT_RULES",
    "FORBIDDEN_ATTRS",
    "FORBIDDEN_NAMES",
    "FORMAT_ACCESS",
    "PRIVATE_OK",
    "SECRET_PATTERNS",
    "STDLIB_PURE",
    "StaticRules",
    "TOP_LEVEL_ALLOWED",
]
