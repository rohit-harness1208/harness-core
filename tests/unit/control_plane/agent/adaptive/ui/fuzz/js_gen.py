"""A seeded random generator of JS/JSX programs, built to stress the places where
a tokenizer and a real parser disagree: ``/`` as division or regex, ``<`` as
comparison or JSX, ``}`` closing a block or an object, keywords as property names,
postfix versus prefix ``++``, ASI, comments, string/template escapes and nested
template literals. Names the gate cares about (``fetch``, ``eval``, ``constructor``)
are sprinkled in both code and string/regex/comment positions."""

from __future__ import annotations

import random

NAMES = ["a", "b", "c", "o", "x1", "fetch", "eval", "constructor", "u", "v"]
KEYWORD_PROPS = [
    "return", "in", "of", "new", "typeof", "delete", "void", "default", "case",
    "else", "do", "class", "if", "instanceof", "throw", "yield", "await", "this",
]  # fmt: skip
OPS = ["+", "-", "*", "/", "%", "<", ">", "==", "&&", "||", "??", "&", "|", "^", "<<"]
STR_BITS = [
    "a", "fetch", "eval", "\\n", "\\x66etch", "\\u0066etch", "\\u{66}etch", "\\\\",
    "/", "//", "/*", "*/", "<div>", "</a>", "${", "}", "{", "`", " ", "-", "constructor",
    "\\\n", "\\0", "&amp;", "(", ")", "[", "]", ";",
]  # fmt: skip
RE_BITS = [
    "a", "fetch", "\\/", "[/]", "[^/]+", "(?:x)", "\\d", "'", '"', "`", "{", "}",
    "<", ">", "\\\\", "x*", "[a-z]", "\\(", "\\)", "\\[",
]  # fmt: skip
TEXT_BITS = ["hi", "fetch(u)", "/", "//", "'", '"', "&amp;", "a > b", ")", "}x", " "]


class Gen:
    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)

    # ---------- atoms ----------

    def pick(self, items):
        return self.r.choice(items)

    def string(self) -> str:
        q = self.pick(["'", '"'])
        body = "".join(self.pick(STR_BITS) for _ in range(self.r.randint(0, 4)))
        body = body.replace(q, "\\" + q) if q in body else body
        # a lone trailing backslash would eat the quote
        if body.endswith("\\") and not body.endswith("\\\\"):
            body += "\\"
        return q + body + q

    def template(self, d: int) -> str:
        out = ["`"]
        for _ in range(self.r.randint(0, 3)):
            if self.r.random() < 0.4 and d > 0:
                out.append("${" + self.expr(d - 1) + "}")
            else:
                bit = self.pick(
                    [
                        "a",
                        "fetch",
                        "\\`",
                        "\\${",
                        "$",
                        "{",
                        "}",
                        "\n",
                        "'",
                        '"',
                        "/",
                        "\\u0066",
                        "<b>",
                    ]
                )
                out.append(bit)
        out.append("`")
        return "".join(out)

    def regex(self) -> str:
        body = "".join(self.pick(RE_BITS) for _ in range(self.r.randint(1, 3)))
        return "/" + body + "/" + self.pick(["", "g", "i", "gi"])

    def number(self) -> str:
        return self.pick(["0", "1", "2.5", ".5", "1e3", "0x1f", "1_0", "5n"])

    def comment(self) -> str:
        if self.r.random() < 0.5:
            return "//" + self.pick(["fetch(u)", "'", '"', "`", "/", "*/", " c"]) + "\n"
        return "/*" + self.pick(["fetch(u)", "'", '"', "`", "//", "\n", " c "]) + "*/"

    def ws(self) -> str:
        r = self.r.random()
        if r < 0.55:
            return " "
        if r < 0.7:
            return ""
        if r < 0.85:
            return "\n"
        return self.comment() if r < 0.97 else "\t"

    # ---------- expressions ----------

    def expr(self, d: int) -> str:
        if d <= 0:
            return self.atom(d)
        k = self.r.random()
        if k < 0.22:
            return self.atom(d)
        if k < 0.42:
            return (
                self.expr(d - 1)
                + self.ws()
                + self.pick(OPS)
                + self.ws()
                + self.expr(d - 1)
            )
        if k < 0.52:  # keywords as property names, then maybe a division
            return self.expr_primary(d - 1) + "." + self.pick(KEYWORD_PROPS + NAMES)
        if k < 0.60:
            return self.expr_primary(d - 1) + "(" + self.args(d - 1) + ")"
        if k < 0.66:
            return "(" + self.expr(d - 1) + ")"
        if k < 0.72:
            return "[" + self.args(d - 1) + "]"
        if k < 0.80:
            return self.obj(d - 1)
        if k < 0.85:
            return self.pick(["a", "b", "o.x"]) + self.pick(["++", "--"])
        if k < 0.88:
            return self.pick(
                ["++", "--", "!", "-", "typeof ", "void "]
            ) + self.expr_primary(d - 1)
        if k < 0.93:
            return (
                "("
                + self.pick(["a", "b", "()", "a, b"])
                + ")=>"
                + self.pick([self.expr(d - 1), "{" + self.stmts(d - 1, 2) + "}"])
            )
        if k < 0.97:
            return self.jsx(d - 1)
        return self.expr_primary(d - 1) + "?." + self.pick(KEYWORD_PROPS + NAMES)

    def expr_primary(self, d: int) -> str:
        r = self.r.random()
        if r < 0.5:
            return self.pick(NAMES)
        if r < 0.7:
            return "(" + self.expr(max(d, 0)) + ")"
        return self.atom(d)

    def atom(self, d: int) -> str:
        r = self.r.random()
        if r < 0.35:
            return self.pick(NAMES)
        if r < 0.45:
            return self.number()
        if r < 0.62:
            return self.string()
        if r < 0.74:
            return self.template(max(d, 0))
        if r < 0.86:
            return self.regex() if self.r.random() < 0.5 else self.pick(NAMES)
        return self.pick(["null", "true", "undefined"])

    def args(self, d: int) -> str:
        return ", ".join(self.expr(d) for _ in range(self.r.randint(0, 3)))

    def obj(self, d: int) -> str:
        parts = []
        for _ in range(self.r.randint(0, 3)):
            k = self.r.random()
            if k < 0.5:
                parts.append(self.pick(NAMES + KEYWORD_PROPS) + ": " + self.expr(d))
            elif k < 0.7:
                parts.append("[" + self.expr(d) + "]: " + self.expr(d))
            elif k < 0.85:
                parts.append("..." + self.expr_primary(d))
            else:
                parts.append(self.string() + ": " + self.expr(d))
        return "{" + ", ".join(parts) + "}"

    # ---------- JSX ----------

    def jsx(self, d: int) -> str:
        tag = self.pick(["div", "span", "Card", "a", "svg", "b"])
        attrs = ""
        for _ in range(self.r.randint(0, 2)):
            k = self.r.random()
            if k < 0.4:
                attrs += (
                    " title="
                    + self.pick(['"', "'"])
                    + self.pick(TEXT_BITS).replace('"', "").replace("'", "")
                    + self.pick(['"', "'"])
                    if False
                    else ""
                )
                q = self.pick(['"', "'"])
                attrs += " title=" + q + self.pick(TEXT_BITS).replace(q, "") + q
            elif k < 0.8:
                attrs += " data-x={" + self.expr(max(d - 1, 0)) + "}"
            else:
                attrs += " {..." + self.pick(NAMES) + "}"
        if self.r.random() < 0.3:
            return "<" + tag + attrs + " />"
        kids = ""
        for _ in range(self.r.randint(0, 3)):
            k = self.r.random()
            if k < 0.4:
                kids += self.pick(TEXT_BITS)
            elif k < 0.7:
                kids += "{" + self.expr(max(d - 1, 0)) + "}"
            elif k < 0.8 and d > 0:
                kids += self.jsx(d - 1)
            elif k < 0.9:
                kids += "{/* c */}"
            else:
                kids += "\n"
        # text containing '{' '<' would not be valid; TEXT_BITS has none of them
        return "<" + tag + attrs + ">" + kids + "</" + tag + ">"

    # ---------- statements ----------

    def stmt(self, d: int) -> str:
        k = self.r.random()
        end = self.pick([";", ";", "\n", ""])
        if k < 0.25:
            return (
                "const "
                + self.pick(["v", "w", "q"])
                + str(self.r.randint(0, 99))
                + " = "
                + self.expr(d)
                + end
            )
        if k < 0.42:
            return self.expr(d) + (end if end else ";")
        if k < 0.50:
            return (
                "if ("
                + self.expr(d)
                + ") "
                + self.pick(
                    [
                        "/re/.test(a);",
                        self.expr(d) + ";",
                        "{" + self.stmts(d - 1, 2) + "}",
                    ]
                )
            )
        if k < 0.58:
            return (
                "{"
                + self.stmts(d - 1, 2)
                + "}"
                + self.pick(["\n", ""])
                + self.pick(["/re/.test(fetch(u));", "/re/g.exec(a);", "a;", ""])
            )
        if k < 0.66:
            return (
                "for (const k of "
                + self.expr(d)
                + ") "
                + self.pick(["a;", "{}", "/x/.test(k);"])
            )
        if k < 0.72:
            return (
                "function f"
                + str(self.r.randint(0, 9))
                + "(a){"
                + self.pick(
                    [
                        "return " + self.expr(d),
                        "return /x/.test(a)",
                        "return\n/x/.test(a)",
                    ]
                )
                + ";}"
            )
        if k < 0.80:
            return "while (" + self.expr(d) + ") /re/.test(a);"
        if k < 0.88:
            return (
                "var "
                + self.pick(NAMES)
                + " = "
                + self.expr(d)
                + "\n"
                + self.pick(["/re/.test(a)", "++a", "(b)", "[b]", "`t`"])
            )
        return self.comment() + self.stmt(d - 1) if d > 0 else ";"

    def stmts(self, d: int, n: int) -> str:
        return "\n".join(self.stmt(max(d, 0)) for _ in range(self.r.randint(1, n)))

    def program(self) -> str:
        body = self.stmts(self.r.randint(1, 3), self.r.randint(1, 4))
        return (
            "const o = {}, a = 1, b = 2, c = 3, x1 = 0, u = 'u', v = 1;\nfunction App() {\n"
            + body
            + "\n  return null;\n}\n"
        )
