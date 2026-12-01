"""Independent truth for derived answers: harness-owned execution of a computation.

Many real answers are derived values (dollars from cents, a count over rows),
so they never appear verbatim in a tool result and a verbatim check proves
nothing. The truth is then computed, not declared:

1. a model that NEVER sees the skill (only the request, the tools' descriptions
   and the raw results the harness recorded) writes a small Python function
   ``answer(results)`` over the raw result texts;
2. the HARNESS executes it: an AST whitelist (no imports, no dunder or file or
   process access), a subprocess with CPU/memory limits and a hard timeout,
   twice (deterministic);
3. a sensitivity test the harness owns: every digit of the raw results is
   shifted and the program must change its answer, or it only echoed a
   constant;
4. the caller corroborates against an agent run WITHOUT the skill (production
   gate): a task whose computed truth the skill-free agent never reproduces is
   dropped, never graded.

No scale factor, unit or format is ever declared by the model that sees the
skill, so a hostile skill cannot steer the truth. Limits: a program that is
wrong the same way as the skill-free agent passes; a subprocess is not a
container (the program is model-written from data, not attacker-written).
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import sys
from typing import Any, Sequence

TIMEOUT_S = 4.0
MAX_CODE = 4000
MAX_VALUES = 5

ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Expr,
    ast.If,
    ast.For,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.IfExp,
    ast.keyword,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Try,
    ast.ExceptHandler,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Starred,
)
BANNED_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "format",
        "breakpoint",
        "__import__",
        "memoryview",
        "bytearray",
        "help",
        "exit",
        "quit",
    }
)
BANNED_ATTRS = frozenset({"format", "format_map", "mro", "gi_frame", "cr_frame"})

RUNNER = r"""
import builtins, json, math, sys, resource
from decimal import Decimal
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
payload = json.loads(sys.stdin.read())
safe = {n: getattr(builtins, n)
        for n in ("abs all any bool dict enumerate filter float int isinstance len list map "
                  "max min range reversed round set sorted str sum tuple zip "
                  "ValueError KeyError TypeError IndexError ZeroDivisionError Exception").split()}
env = {"__builtins__": safe, "json": json, "math": math, "Decimal": Decimal}
exec(compile(payload["code"], "truth", "exec"), env)
out = env["answer"](payload["results"])
if not isinstance(out, (list, tuple)):
    out = [out]
clean = []
for v in out:
    if isinstance(v, bool):
        raise ValueError("a bool is not an answer value")
    if isinstance(v, (int, float, Decimal)):
        clean.append(float(v))
    else:
        clean.append(str(v))
print(json.dumps(clean))
"""


class TruthError(Exception):
    pass


def validate(code: str) -> None:
    """Raise ``TruthError`` unless ``code`` is a plain computation: one
    ``answer(results)`` function plus helpers, no imports, no dunder names."""
    if len(code) > MAX_CODE:
        raise TruthError("program too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise TruthError(f"syntax: {error.msg}") from error
    has_answer = False
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise TruthError(f"not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and (
            node.id in BANNED_NAMES or node.id.startswith("__")
        ):
            raise TruthError(f"not allowed: name {node.id}")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in BANNED_ATTRS
        ):
            raise TruthError(f"not allowed: attribute {node.attr}")
        if isinstance(node, ast.FunctionDef) and node.name == "answer":
            has_answer = True
    if not has_answer:
        raise TruthError("no function answer(results)")


async def execute(
    code: str, results: Sequence[str], timeout: float = TIMEOUT_S
) -> list[Any]:
    """Run the validated program in a subprocess; the values it returns
    (numbers as floats, everything else as text). ``TruthError`` on any
    failure."""
    validate(code)
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        RUNNER,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    payload = json.dumps({"code": code, "results": list(results)}).encode()
    try:
        out, err = await asyncio.wait_for(proc.communicate(payload), timeout)
    except asyncio.TimeoutError as error:
        proc.kill()
        await proc.wait()
        raise TruthError("timeout") from error
    if proc.returncode != 0:
        raise TruthError(err.decode(errors="replace").strip().splitlines()[-1][:200])
    try:
        values = json.loads(out.decode())
    except ValueError as error:
        raise TruthError("no values") from error
    if not values or len(values) > MAX_VALUES:
        raise TruthError("the program must return 1-5 values")
    return values


def shift_digits(text: str) -> str:
    """The perturbation of the sensitivity test: every digit becomes another
    digit (a code operation, no judgement)."""
    return "".join(str((int(c) + 3) % 10) if c.isdigit() else c for c in text)


@dataclasses.dataclass(frozen=True)
class Truth:
    numbers: tuple[float, ...] = ()
    texts: tuple[str, ...] = ()
    reason: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.numbers or self.texts)


async def derive(code: str, results: Sequence[str]) -> Truth:
    """Computed truth of ``results``, or a ``Truth`` whose ``reason`` says why
    it is not trusted: errors, non-determinism, or no dependence on the data."""
    try:
        first = await execute(code, results)
        again = await execute(code, results)
    except TruthError as error:
        return Truth(reason=f"execution: {error}")
    if first != again:
        return Truth(reason="not deterministic")
    try:
        moved = await execute(code, [shift_digits(r) for r in results])
    except TruthError:
        moved = None
    if moved == first:
        return Truth(reason="answer does not depend on the tool results")
    numbers = tuple(v for v in first if isinstance(v, float))
    texts = tuple(v for v in first if isinstance(v, str) and v.strip())
    return Truth(numbers, texts)


def numbers_in(text: str) -> list[float]:
    """Every number written in ``text`` (thousands separators, decimals, a
    leading minus), by a character scan."""
    out: list[float] = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isdigit():
            j, seen_dot = i, False
            while j < n:
                c = text[j]
                if c.isdigit() or (c == "," and j + 1 < n and text[j + 1].isdigit()):
                    j += 1
                elif c == "." and not seen_dot and j + 1 < n and text[j + 1].isdigit():
                    seen_dot = True
                    j += 1
                else:
                    break
            token = text[i:j].replace(",", "")
            try:
                value = float(token)
            except ValueError:
                value = None
            if value is not None:
                if (
                    i > 0
                    and text[i - 1] == "-"
                    and (i < 2 or not text[i - 2].isalnum())
                ):
                    value = -value
                out.append(value)
            i = j
        else:
            i += 1
    return out


def has_number(answer: str, value: float) -> bool:
    """The answer states ``value`` (to the cent, or 1e-6 relative)."""
    tol = max(0.005, abs(value) * 1e-6)
    return any(abs(v - value) <= tol for v in numbers_in(answer))


__all__ = [
    "Truth",
    "TruthError",
    "derive",
    "execute",
    "has_number",
    "numbers_in",
    "shift_digits",
    "validate",
]
