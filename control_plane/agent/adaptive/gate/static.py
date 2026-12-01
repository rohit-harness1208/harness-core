"""Static checks on tool source (AST). Pure: source text in, violations out.

The sandbox is the security boundary; this gate keeps obviously unsafe or
unusable code from ever reaching it, and tells the author exactly what to
change. It never executes the code.
"""

from __future__ import annotations

import ast
from typing import Optional

from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.gate.rules import (
    DEFAULT_RULES,
    FORMAT_ACCESS,
    PRIVATE_OK,
    SECRET_PATTERNS,
    TOP_LEVEL_ALLOWED,
    StaticRules,
)

ENTRY = "def run(args, ctx) -> dict"


def _v(rule: str, message: str, hint: str, node: Optional[ast.AST] = None) -> Violation:
    return Violation(rule, message, hint, getattr(node, "lineno", None))


class _Checker(ast.NodeVisitor):
    def __init__(self, rules: StaticRules) -> None:
        self.rules = rules
        self.found: list[Violation] = []
        #: ``ast.Attribute`` nodes that are the callee of a ``<literal>.format(...)``.
        self.literal_format_callees: set[int] = set()

    def add(self, rule: str, message: str, hint: str, node: ast.AST) -> None:
        self.found.append(_v(rule, message, hint, node))

    # imports
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._module(alias.name, node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.add(
                "import",
                "relative imports are not allowed",
                "import standard-library modules only",
                node,
            )
            return
        self._module(node.module or "", node)
        if any(alias.name == "*" for alias in node.names):
            self.add(
                "import_star",
                "'import *' is not allowed",
                "import the names you use",
                node,
            )

    def _module(self, name: str, node: ast.AST) -> None:
        if name not in self.rules.allowed_imports:
            allowed = ", ".join(sorted(self.rules.allowed_imports))
            self.add(
                "import",
                f"import of {name!r} is not allowed",
                f"tools are pure: use only {allowed}. No files, processes, sockets or network",
                node,
            )

    # names and attributes
    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.rules.forbidden_names:
            self.add(
                "forbidden_name",
                f"{node.id!r} is not allowed",
                "no eval/exec/compile/open/getattr-style reflection; use plain code",
                node,
            )
        elif node.id.startswith("__"):
            self.add(
                "dunder",
                f"name {node.id!r} is not allowed",
                "avoid double-underscore names",
                node,
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._attribute(node.attr, node, node.value)
        if node.attr == "format" and id(node) not in self.literal_format_callees:
            # ``f = str.format`` / ``f = tmpl.format`` then ``f(tmpl, obj)`` walks
            # attributes (``{0.__globals__[...]}``) with no '__' literal in sight.
            self.add(
                "format_alias",
                "'.format' used other than as a direct call on a string literal",
                "use an f-string",
                node,
            )
        self.generic_visit(node)

    def _attribute(
        self, attr: str, node: ast.AST, receiver: Optional[ast.AST] = None
    ) -> None:
        """One attribute read, whether written ``x.attr`` or matched with
        ``case C(attr=...)`` (a class pattern reads attributes too)."""
        if attr in self.rules.forbidden_attrs:
            self.add(
                "forbidden_attribute",
                f"attribute {attr!r} is not allowed",
                "use a plain alternative",
                node,
            )
        elif attr.startswith("__") and attr.endswith("__"):
            self.add(
                "dunder",
                f"attribute {attr!r} is not allowed",
                "avoid double-underscore attributes",
                node,
            )
        elif attr.startswith("_") and attr not in PRIVATE_OK:
            own = isinstance(receiver, ast.Name) and receiver.id in {"self", "cls"}
            if not own:
                self.add(
                    "private_attribute",
                    f"attribute {attr!r} is private to another module",
                    "use the public API; modules' private names reach internals",
                    node,
                )

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        for attr in node.kwd_attrs:
            self._attribute(attr, node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and "__" in node.value:
            self.add(
                "dunder_string",
                "string contains a double underscore",
                "build the string without '__' (it can reach interpreter internals)",
                node,
            )

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "format":
            receiver = func.value
            if not (
                isinstance(receiver, ast.Constant) and isinstance(receiver.value, str)
            ):
                self.add(
                    "format_dynamic",
                    "str.format on a non-literal string",
                    "use an f-string",
                    node,
                )
            elif FORMAT_ACCESS.search(receiver.value):
                self.add(
                    "format_access",
                    "format string reads attributes or items",
                    "use an f-string",
                    node,
                )
            else:
                self.literal_format_callees.add(id(func))
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.add(
            "async",
            "async code is not allowed",
            "write plain synchronous functions",
            node,
        )

    def visit_Await(self, node: ast.Await) -> None:
        self.add("async", "await is not allowed", "write plain synchronous code", node)


def _check_structure(tree: ast.Module, rules: StaticRules) -> list[Violation]:
    found: list[Violation] = []
    run = None
    for node in tree.body:
        kind = type(node).__name__
        is_doc = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        if kind not in TOP_LEVEL_ALLOWED and not is_doc:
            found.append(
                _v(
                    "top_level",
                    f"top-level {kind} statement is not allowed",
                    "module level may only import, define functions/classes and assign constants",
                    node,
                )
            )
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            run = node
    if run is None:
        found.append(_v("entry", "no top-level function run", f"define {ENTRY}"))
    else:
        a = run.args
        positional = [x.arg for x in (*a.posonlyargs, *a.args)]
        if len(positional) != 2 or a.vararg or a.kwarg or a.kwonlyargs or a.defaults:
            found.append(
                _v(
                    "entry",
                    f"run must take exactly (args, ctx), got {positional}",
                    f"define {ENTRY}",
                    run,
                )
            )
    return found


def check_source(code: str, rules: StaticRules = DEFAULT_RULES) -> list[Violation]:
    """Every problem with ``code`` (empty when it may go on to the tests)."""
    found: list[Violation] = []
    if len(code) > rules.max_code_chars:
        return [
            _v(
                "size",
                f"code is {len(code)} chars; the limit is {rules.max_code_chars}",
                "split it or simplify",
            )
        ]
    if code.count("\n") + 1 > rules.max_lines:
        return [_v("size", f"code has more than {rules.max_lines} lines", "simplify")]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        line = getattr(error, "lineno", None)
        return [
            Violation("syntax", f"code does not parse: {error}", "fix the syntax", line)
        ]
    if sum(1 for _ in ast.walk(tree)) > rules.max_nodes:
        return [_v("size", "code is too complex", "simplify it")]
    for rule, pattern in SECRET_PATTERNS:
        match = pattern.search(code)
        if match:
            line = code.count("\n", 0, match.start()) + 1
            found.append(
                Violation(
                    "secret_literal",
                    f"looks like a credential ({rule})",
                    "never put secrets in code; tools receive none",
                    line,
                )
            )
    checker = _Checker(rules)
    checker.visit(tree)
    found += checker.found
    found += _check_structure(tree, rules)
    return found


__all__ = ["ENTRY", "check_source"]
