"""A JavaScript / TSX tokenizer with real JSX handling (stdlib only).

The ``ui.react`` gate needs to know what a source file *is*, not what it looks
like, so it works on tokens: comments and string contents never match as code,
string escapes are decoded before they are checked (``"\\u0063onstructor"`` is
``constructor``), a regex literal is told from a division by what precedes it,
and JSX is parsed into tags, attributes, text and expression containers.

Why a tokenizer and not Node or a regex pass: the backend must not need Node in
its image or run a second runtime to judge a card, and a tokenizer-level checker
cannot be fooled by quoting tricks the way a regex can. It is not a full parser:
it does not build an expression tree, so rules that need one (scope, data flow)
are out of reach; the gate keeps them out of its contract instead of guessing
(see ``react_check`` for the rules, and the iframe sandbox as the real boundary).
"""

from __future__ import annotations

import dataclasses
import html
import re

#: Reserved words after which an expression starts (so ``<`` is JSX and ``/`` a
#: regex). Only when used as keywords: after a ``.`` or ``?.`` the same word is a
#: property name (``o.return / x / 1`` divides), and ``of`` is a keyword only in
#: the head of a ``for (``; elsewhere it is an ordinary name.
_EXPR_KEYWORDS = frozenset(
    "return typeof instanceof in new delete void throw case default else do "
    "yield await extends export".split()
)
#: Words whose ``( ... )`` is a statement head: what follows ``)`` is a statement
#: (so ``/`` starts a regex), not a value.
_HEAD_WORDS = frozenset("if while for with".split())
#: What may precede a ``{`` that opens a BLOCK (a statement list).
_BLOCK_AFTER_WORDS = frozenset("else do try finally".split())
_NUMBER = re.compile(
    r"0[xXbBoO][0-9a-fA-F_]+n?|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?n?"
)
_REGEX = re.compile(r"/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+/[a-zA-Z]*")
_JSX_NAME = re.compile(r"[A-Za-z_$][\w$]*(?:[.:-][\w$]+)*")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}


#: How deep templates, JSX containers and JSX elements may nest. The lexer
#: recurses for each; without a bound a few thousand ``${`` or ``<a>`` raise
#: RecursionError (a crash, not a refusal).
MAX_NESTING = 64


class JsSyntaxError(Exception):
    def __init__(self, message: str, line: int) -> None:
        super().__init__(message)
        self.message = message
        self.line = line


@dataclasses.dataclass(frozen=True)
class Token:
    #: id num str tpl re p | jsx_open jsx_close jsx_attr jsx_spread jsx_text
    kind: str
    value: str
    line: int
    #: jsx_open: "self" for ``<a/>``; jsx_attr: "str"|"expr"|"bool";
    #: str: "attr" for a JSX attribute string; p: "jsx" for a container brace
    extra: str = ""


def _ident_start(c: str) -> bool:
    return c.isalpha() or c in "_$"


def _ident_part(c: str) -> bool:
    return c.isalnum() or c in "_$"


class _Lexer:
    def __init__(self, source: str) -> None:
        self.s = source
        self.n = len(source)
        self.i = 0
        self.line = 1
        self.out: list[Token] = []
        self.nesting = 0
        #: open ``(``: "head" after if/while/for/with, "for" for a for head, else ""
        self.parens: list[str] = []
        #: open code ``{``: "blk" (statements), "obj" (an object literal) or "unk"
        self.braces: list[str] = []

    def fail(self, message: str) -> JsSyntaxError:
        return JsSyntaxError(message, self.line)

    def emit(self, kind: str, value: str, extra: str = "") -> None:
        self.out.append(Token(kind, value, self.line, extra))

    # ---------- state ----------

    def _prev_is_value(self) -> bool:
        """Does the code so far end with a value (so ``/`` divides and ``<``
        compares)? Answered as a JavaScript parser would. When it truly cannot be
        told (``}`` closing an unclassified brace), the source is refused: a wrong
        guess would let a regex or a string swallow live code."""
        if not self.out:
            return False
        t = self.out[-1]
        if t.kind in ("num", "str", "tpl", "re"):
            return True
        if t.kind == "id":
            if (
                len(self.out) >= 2
                and self.out[-2].kind == "p"
                and (self.out[-2].value in (".", "?."))
            ):
                return True  # a property name, whatever it is called
            if t.value == "of":
                return not (self.parens and self.parens[-1] == "for")
            return t.value not in _EXPR_KEYWORDS
        if t.kind == "jsx_close" or (t.kind == "jsx_open" and t.extra == "self"):
            return True
        if t.kind != "p":
            return False
        if t.value == "]":
            return True
        if t.value == ")":
            return t.extra != "head"
        if t.value == "}" and t.extra != "jsx":
            if t.extra == "blk":
                return False
            if t.extra == "obj":
                return True
            raise self.fail(
                "cannot tell whether '/' or '<' after this '}' starts an expression; "
                "put a ';' or parentheses around it"
            )
        if t.value in ("+", "-") and len(self.out) >= 2:
            before = self.out[-2]
            if before.kind == "p" and before.value == t.value and before.line == t.line:
                # ``a++ / b`` (postfix, a value) versus ``a\n++ /re/`` (prefix)
                return self._postfix_before(len(self.out) - 2)
        return False

    def _postfix_before(self, index: int) -> bool:
        """Is the ``++``/``--`` pair that starts at ``index`` a postfix operator?
        Yes when what precedes it is a value on the same line."""
        if index == 0 or self.out[index - 1].line != self.out[index].line:
            return False  # a newline before ``++`` makes it a prefix operator
        saved = self.out
        self.out = saved[:index]
        try:
            return self._prev_is_value()
        finally:
            self.out = saved

    # ---------- scanning helpers ----------

    def _skip_space(self) -> None:
        s, n = self.s, self.n
        while self.i < n:
            c = s[self.i]
            if c == "\n":
                self.line += 1
                self.i += 1
            elif c in " \t\r\f\v ﻿":
                self.i += 1
            elif s.startswith("//", self.i):
                while self.i < n and s[self.i] != "\n":
                    self.i += 1
            elif s.startswith("/*", self.i):
                end = s.find("*/", self.i + 2)
                if end < 0:
                    raise self.fail("unterminated comment")
                self.line += s.count("\n", self.i, end)
                self.i = end + 2
            else:
                return

    def _escape(self) -> str:
        """Decode the escape after a backslash (``self.i`` is on the char)."""
        s = self.s
        c = s[self.i : self.i + 1]
        self.i += 1
        if c == "x":
            digits = s[self.i : self.i + 2]
            self.i += 2
            return self._chr(digits)
        if c == "u":
            if s[self.i : self.i + 1] == "{":
                end = s.find("}", self.i)
                digits = s[self.i + 1 : end]
                self.i = end + 1
            else:
                digits = s[self.i : self.i + 4]
                self.i += 4
            return self._chr(digits)
        if c == "\n":
            self.line += 1
            return ""
        return _ESCAPES.get(c, c)

    def _chr(self, digits: str) -> str:
        try:
            return chr(int(digits, 16))
        except (ValueError, OverflowError):
            raise self.fail("bad escape sequence") from None

    def _string(self, quote: str) -> None:
        s = self.s
        self.i += 1
        buf: list[str] = []
        while True:
            if self.i >= self.n or s[self.i] == "\n":
                raise self.fail("unterminated string")
            c = s[self.i]
            if c == quote:
                self.i += 1
                break
            if c == "\\":
                self.i += 1
                buf.append(self._escape())
            else:
                buf.append(c)
                self.i += 1
        self.emit("str", "".join(buf))

    def _template(self) -> None:
        s = self.s
        self.i += 1
        buf: list[str] = []
        while True:
            if self.i >= self.n:
                raise self.fail("unterminated template literal")
            c = s[self.i]
            if c == "`":
                self.i += 1
                self.emit("tpl", "".join(buf))
                return
            if c == "\\":
                self.i += 1
                buf.append(self._escape())
            elif s.startswith("${", self.i):
                self.emit("tpl", "".join(buf))
                buf = []
                self.i += 2
                self.emit("p", "${")
                self.code(nested=True)
                self.emit("p", "}")
                self.i += 1
            else:
                if c == "\n":
                    self.line += 1
                buf.append(c)
                self.i += 1

    # ---------- code ----------

    def code(self, nested: bool) -> None:
        """Tokens until the ``}`` that closes the enclosing container (left
        unconsumed) or the end of the source at top level."""
        if nested:
            self.nesting += 1
            if self.nesting > MAX_NESTING:
                raise self.fail("nested too deeply")
        try:
            self._code(nested)
        finally:
            if nested:
                self.nesting -= 1

    def _code(self, nested: bool) -> None:
        s = self.s
        depth = 0
        while True:
            self._skip_space()
            if self.i >= self.n:
                if nested:
                    raise self.fail("unclosed '{'")
                return
            c = s[self.i]
            if _ident_start(c):
                j = self.i + 1
                while j < self.n and _ident_part(s[j]):
                    j += 1
                self.emit("id", s[self.i : j])
                self.i = j
            elif c == "\\":
                raise self.fail("escapes in identifiers are not allowed")
            elif c.isdigit() or (c == "." and s[self.i + 1 : self.i + 2].isdigit()):
                m = _NUMBER.match(s, self.i)
                assert m
                self.emit("num", m.group())
                self.i = m.end()
            elif c in "'\"":
                self._string(c)
            elif c == "`":
                self._template()
            elif c == "{":
                depth += 1
                self.braces.append(self._brace_kind())
                self.emit("p", "{")
                self.i += 1
            elif c == "}":
                if depth == 0:
                    if nested:
                        return
                    raise self.fail("unexpected '}'")
                depth -= 1
                self.emit("p", "}", self.braces.pop())
                self.i += 1
            elif c == "(":
                prev = self.out[-1] if self.out else None
                head = ""
                if prev is not None and prev.kind == "id" and prev.value in _HEAD_WORDS:
                    if not (len(self.out) >= 2 and self.out[-2].value in (".", "?.")):
                        head = "for" if prev.value == "for" else "head"
                self.parens.append(head)
                self.emit("p", "(")
                self.i += 1
            elif c == ")":
                head = self.parens.pop() if self.parens else ""
                self.emit("p", ")", "head" if head else "")
                self.i += 1
            elif c == "/" and not self._prev_is_value():
                m = _REGEX.match(s, self.i)
                if not m:
                    raise self.fail("bad regular expression")
                self.emit("re", m.group())
                self.i = m.end()
            elif c == "<" and self._jsx_here():
                self._jsx_element()
            else:
                for op in ("...", "=>", "?.", "??"):
                    if s.startswith(op, self.i) and not (
                        op == "?." and s[self.i + 2 : self.i + 3].isdigit()
                    ):
                        self.emit("p", op)
                        self.i += len(op)
                        break
                else:
                    self.emit("p", c)
                    self.i += 1

    def _brace_kind(self) -> str:
        """What a ``{`` opens, from what precedes it: ``blk`` (statements; what
        follows its ``}`` starts a statement), ``obj`` (an object literal, a
        value) or ``unk`` (cannot be told; refused only if a ``/`` or ``<`` that
        needs to know follows its ``}``)."""
        if not self.out:
            return "blk"
        t = self.out[-1]
        if t.kind == "p":
            if t.value in (";", "{", "=>"):
                return "blk"
            if t.value == "}":
                return "blk" if t.extra == "blk" else "unk"
            if t.value == ")":
                return "blk"  # a function, if, for, while or switch body
            if t.value == "]":  # ``[]\n{`` : a newline ends the statement (ASI)
                return "blk" if t.line != self.line else "unk"
            if t.value in ("+", "-") and self._prev_is_value():  # ``a++\n{``
                return "blk" if t.line != self.line else "unk"
            if t.value == ":":
                return "unk"  # object value / ternary arm / label / type
            if t.value == "(" or t.extra == "jsx":
                return "obj" if t.value == "(" else "unk"
            return "obj"  # after an operator, ``,``, ``[``, ``=`` and the like
        if t.kind == "id":
            if len(self.out) >= 2 and self.out[-2].value in (".", "?."):
                return "unk"
            if t.value in _BLOCK_AFTER_WORDS:
                return "blk"
            if t.value in _EXPR_KEYWORDS:
                return "obj"  # ``return {`` ``case {`` ``=> `` and so on
            # ``class A {`` is a block; ``x\n{`` is a block by ASI; else unknown
            return "blk" if t.line != self.line else "unk"
        return "blk" if t.line != self.line else "unk"

    def _jsx_here(self) -> bool:
        if self._prev_is_value():
            return False
        nxt = self.s[self.i + 1 : self.i + 2]
        return nxt == ">" or _ident_start(nxt)

    # ---------- jsx ----------

    def _container(self) -> None:
        self.i += 1  # {
        self.emit("p", "{", "jsx")
        self.code(nested=True)
        self.emit("p", "}", "jsx")
        self.i += 1

    def _jsx_element(self) -> None:
        self.nesting += 1
        if self.nesting > MAX_NESTING:
            raise self.fail("nested too deeply")
        try:
            self._jsx_element_body()
        finally:
            self.nesting -= 1

    def _jsx_element_body(self) -> None:
        s = self.s
        self.i += 1  # <
        self._skip_space()
        m = _JSX_NAME.match(s, self.i)
        name = m.group() if m else ""
        if m:
            self.i = m.end()
        elif s[self.i : self.i + 1] != ">":
            raise self.fail("bad JSX tag")
        index = len(self.out)
        self.emit("jsx_open", name)
        while True:
            self._skip_space()
            if self.i >= self.n:
                raise self.fail(f"unclosed JSX tag <{name}")
            c = s[self.i]
            if c == ">":
                self.i += 1
                self._jsx_children(name)
                return
            if s.startswith("/>", self.i):
                self.i += 2
                tok = self.out[index]
                self.out[index] = dataclasses.replace(tok, extra="self")
                return
            if c == "{":
                self.i += 1
                self._skip_space()
                if not s.startswith("...", self.i):
                    raise self.fail("only spread is allowed in a JSX tag")
                self.i += 3
                self.emit("jsx_spread", "")
                self.emit("p", "{", "jsx")
                self.code(nested=True)
                self.emit("p", "}", "jsx")
                self.i += 1
                continue
            m = _JSX_NAME.match(s, self.i)
            if not m:
                raise self.fail(f"bad attribute in <{name}>")
            attr = m.group()
            self.i = m.end()
            self._skip_space()
            if s[self.i : self.i + 1] != "=":
                self.emit("jsx_attr", attr, "bool")
                continue
            self.i += 1
            self._skip_space()
            q = s[self.i : self.i + 1]
            if q in ("'", '"'):
                end = s.find(q, self.i + 1)
                if end < 0:
                    raise self.fail("unterminated attribute string")
                raw = s[self.i + 1 : end]
                self.emit("jsx_attr", attr, "str")
                self.emit("str", html.unescape(raw), "attr")
                self.line += raw.count("\n")
                self.i = end + 1
            elif q == "{":
                self.emit("jsx_attr", attr, "expr")
                self._container()
            else:
                raise self.fail(f"attribute {attr!r} needs a string or {{expression}}")

    def _jsx_children(self, name: str) -> None:
        s = self.s
        while True:
            if self.i >= self.n:
                raise self.fail(f"unclosed JSX element <{name}>")
            start = self.i
            while self.i < self.n and s[self.i] not in "<{":
                self.i += 1
            text = s[start : self.i]
            if text.strip():
                self.emit("jsx_text", html.unescape(text))
            self.line += text.count("\n")
            if self.i >= self.n:
                continue
            if s[self.i] == "{":
                self._container()
            elif s.startswith("</", self.i):
                self.i += 2
                self._skip_space()
                m = _JSX_NAME.match(s, self.i)
                closing = m.group() if m else ""
                if m:
                    self.i = m.end()
                self._skip_space()
                if s[self.i : self.i + 1] != ">":
                    raise self.fail("bad closing tag")
                self.i += 1
                if closing != name:
                    raise self.fail(f"</{closing}> closes <{name}>")
                self.emit("jsx_close", closing)
                return
            else:
                self._jsx_element()


def tokenize(source: str) -> list[Token]:
    """Tokens of ``source``; raises ``JsSyntaxError`` on anything malformed."""
    lexer = _Lexer(source)
    lexer.code(nested=False)
    return lexer.out


__all__ = ["JsSyntaxError", "Token", "tokenize"]
