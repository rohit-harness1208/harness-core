"""Static gate for ``ui.react`` artifacts: JSX/TSX source in, violations out.

The backend never executes React; it judges SOURCE, and the frontend renders it
in a sandboxed iframe (the real boundary: no same-origin, CSP ``connect-src
none``). This check is defense in depth and, mostly, a teacher: every
violation names the rule, says what to do instead, and all are reported together
so the model fixes them in one round.

Rules (all data below, none keyed on a client):

* imports only from ``react`` (a hook allow-list) and the design system module
  (its declared components); no dynamic ``import()``, ``require``, re-exports;
* no network (``fetch``, ``XMLHttpRequest``, ``WebSocket``, ``EventSource``,
  ``Worker``, ``eval``, ``Function``, ``import()``, ``new`` of anything but a
  small allow-list), no DOM escapes (``window``, ``document``, ``parent``,
  ``top``, ``localStorage``, ``cookie``, ``ownerDocument`` ...), no reflection
  (``constructor``, ``__proto__``, ``prototype``) even through a quoted name;
* JSX: intrinsic tags from an allow-list (no ``script``, ``iframe``, ``form``,
  ``style`` ...), handlers must be functions (never strings), no ``ref``,
  ``dangerouslySetInnerHTML``, ``srcDoc``, ``className``; links and sources only
  ``#id`` or ``data:image/``;
* tokens only: no raw colors or sizes in style objects or SVG paint attributes,
  every ``var(--x)`` must be a supplied token;
* size and complexity limits, no unbounded loops, no async code.

Known limit: without scope analysis a variable named like a banned global is
refused even when it is local (rename it), and a name built at runtime
(``"fe" + "tch"``) cannot reach a global because bare globals are refused and
computed member access takes no string or template; the iframe sandbox covers
what a tokenizer cannot.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Iterable, Optional

from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.ui.tokenizer import JsSyntaxError, Token, tokenize

DESIGN_MODULE = "@design-system"
ALLOWED_HOOKS = frozenset(
    {
        "useState",
        "useMemo",
        "useCallback",
        "useReducer",
        "useId",
        "useRef",
        "useEffect",
    }
)
#: Names refused anywhere (network, code loading, ambient DOM / storage, timers).
FORBIDDEN_IDS: dict[str, str] = {
    **{
        name: "no network or code loading in a card"
        for name in (
            "fetch XMLHttpRequest WebSocket EventSource Worker SharedWorker "
            "ServiceWorker importScripts WebAssembly eval Function require module "
            "exports process sendBeacon BroadcastChannel MessageChannel "
            "SharedArrayBuffer Atomics"
        ).split()
    },
    **{
        name: "no ambient DOM, storage or global object access in a card"
        for name in (
            "window document globalThis global localStorage sessionStorage "
            "indexedDB caches navigator cookie contentWindow contentDocument "
            "ownerDocument defaultView postMessage getRootNode"
        ).split()
    },
    **{
        name: "no reflection or prototype access in a card"
        for name in (
            "constructor prototype __proto__ __defineGetter__ __defineSetter__ "
            "__lookupGetter__ __lookupSetter__ Proxy Reflect getPrototypeOf "
            "setPrototypeOf getOwnPropertyNames getOwnPropertyDescriptor "
            "getOwnPropertyDescriptors getOwnPropertySymbols defineProperty "
            "defineProperties callee caller arguments this"
        ).split()
    },
    **{
        name: "no raw HTML injection (render JSX instead)"
        for name in (
            "innerHTML outerHTML insertAdjacentHTML dangerouslySetInnerHTML "
            "srcdoc srcDoc"
        ).split()
    },
    **{
        name: "timers are not available in a card (render from state, not time)"
        for name in "setTimeout setInterval setImmediate queueMicrotask".split()
    },
    **{
        name: "async code is not available in a card"
        for name in "async await yield with debugger while do".split()
    },
}
#: Window-like names that are only refused as bare variables (``top`` and
#: ``left`` are fine as CSS keys or properties).
#: Names refused even as a quoted string (they cannot be ordinary text).
STRING_BANNED = frozenset(
    (
        "fetch XMLHttpRequest WebSocket EventSource Worker eval Function "
        "constructor prototype __proto__ innerHTML outerHTML insertAdjacentHTML "
        "dangerouslySetInnerHTML contentWindow contentDocument ownerDocument "
        "defaultView getRootNode globalThis localStorage sessionStorage "
        "indexedDB postMessage importScripts sendBeacon"
    ).split()
)
FORBIDDEN_BARE = frozenset("top parent self frames opener location history".split())
NEW_ALLOWED = frozenset({"Date", "Map", "Set", "Array", "Error", "WeakMap", "Intl"})
FORBIDDEN_TAGS: dict[str, str] = {
    "script": "scripts are not allowed",
    "style": "style tags are not allowed; use the style prop with var(--token)",
    "iframe": "embeds are not allowed",
    "object": "embeds are not allowed",
    "embed": "embeds are not allowed",
    "link": "external resources are not allowed",
    "meta": "document metadata is not allowed",
    "base": "document metadata is not allowed",
    "form": "forms are not allowed (nothing is submitted); use buttons with handlers",
    "video": "media is not allowed",
    "audio": "media is not allowed",
    "source": "media is not allowed",
    "template": "templates are not allowed",
    "slot": "slots are not allowed",
}
INTRINSIC_TAGS = frozenset(
    (
        "div span p h1 h2 h3 h4 h5 h6 ul ol li strong em b i u small br hr "
        "table thead tbody tfoot tr td th caption section header footer main nav "
        "article aside figure figcaption label button a input select option "
        "textarea pre code blockquote dl dt dd "
        "svg g path circle ellipse rect line polyline polygon text tspan title "
        "desc defs lineargradient radialgradient stop clippath mask"
    ).split()
)
# jsx tag lookups are lowercase-insensitive for svg camelCase names
_LINK_ATTRS = frozenset(
    {"href", "src", "xlinkhref", "xlink:href", "action", "formaction", "poster", "data"}
)
_PAINT_ATTRS = frozenset(
    {"fill", "stroke", "stopcolor", "floodcolor", "lightingcolor", "color"}
)
_BANNED_ATTRS: dict[str, str] = {
    "ref": "refs reach the DOM; use state and props instead",
    "classname": "styling is token-based: use the style prop with var(--token) or component props",
    "class": "styling is token-based: use the style prop with var(--token) or component props",
    "is": "custom elements are not allowed",
}
_SIZE_UNITS = r"px|rem|em|vh|vw|vmin|vmax|pt|pc|cm|mm|in|ch|ex|dvh|svh|lvh"
_RAW_SIZE = re.compile(rf"(?<![\w.-])-?(?:\d+\.?\d*|\.\d+)(?:{_SIZE_UNITS})\b")
_UNIT_START = re.compile(rf"^\s*(?:{_SIZE_UNITS})\b")
_HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_COLOR_FN = re.compile(
    r"\b(?:rgb|rgba|hsl|hsla|hwb|lab|lch|oklab|oklch|color|color-mix)\s*\(", re.I
)
_VAR = re.compile(r"var\(\s*--([\w-]+)")
_NAMED_COLORS = frozenset(
    (
        "red green blue yellow orange purple pink black white gray grey brown cyan "
        "magenta lime navy teal maroon olive silver gold indigo violet crimson "
        "coral salmon tomato turquoise khaki beige ivory azure aqua fuchsia "
        "lavender plum orchid tan transparent"
    ).split()
)
_JS_URL = re.compile(r"j\s*a\s*v\s*a\s*s\s*c\s*r\s*i\s*p\s*t\s*:|vbscript:", re.I)
_EXTERNAL = re.compile(r"(?:https?|wss?|ftp)\s*:\s*//|(?<![\w:])//[\w.-]+\.\w", re.I)
_CSS_URL = re.compile(r"url\(\s*(?![\"']?#)", re.I)
#: CSS functions that fetch a url given as a string (no url() token).
_CSS_FETCH = re.compile(
    r"(?<![\w-])(?:-webkit-)?(?:image-set|cross-fade|image|src|element|paint)\(", re.I
)
_PROPERTY_KEYS_SIZE = re.compile(
    r"^(?:padding|margin|width|height|min[A-Z]\w*|max[A-Z]\w*|fontSize|gap|rowGap|"
    r"columnGap|borderRadius|top|left|right|bottom|inset|letterSpacing|flexBasis|"
    r"borderWidth|outlineWidth|border\w*|padding[A-Z]\w*|margin[A-Z]\w*|"
    r"borderRadius|\w*Radius|\w*Size)$"
)
_PROPERTY_KEYS_COLOR = re.compile(
    r"^(?:color|background|backgroundColor|borderColor|border\w*|fill|stroke|"
    r"outlineColor|boxShadow|textShadow|caretColor|accentColor|\w*Color|"
    r"\w*Shadow|background\w*)$"
)
_UNITLESS = frozenset(
    (
        "flex flexGrow flexShrink opacity zIndex fontWeight lineHeight order "
        "gridColumn gridRow aspectRatio zoom scale strokeWidth fillOpacity "
        "strokeOpacity columns tabSize"
    ).split()
)

MAX_SOURCE_CHARS = 24_000
MAX_TOKENS = 6_000
MAX_ELEMENTS = 250
MAX_DEPTH = 24
MAX_FUNCTIONS = 40


@dataclasses.dataclass(frozen=True)
class ReactPolicy:
    """What a source may import and reference, from the active design system."""

    components: frozenset[str] = frozenset()
    token_names: frozenset[str] = frozenset()
    module: str = DESIGN_MODULE
    hooks: frozenset[str] = ALLOWED_HOOKS
    max_chars: int = MAX_SOURCE_CHARS


@dataclasses.dataclass(frozen=True)
class ReactReport:
    violations: tuple[Violation, ...]
    tokens_used: tuple[str, ...] = ()
    components_used: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.violations


def _is(tok: Optional[Token], kind: str, value: Optional[str] = None) -> bool:
    return (
        tok is not None and tok.kind == kind and (value is None or tok.value == value)
    )


class _Check:
    def __init__(self, source: str, policy: ReactPolicy) -> None:
        self.source = source
        self.policy = policy
        self.found: list[Violation] = []
        self._seen: set[tuple[str, str]] = set()
        self.tokens: list[Token] = []
        self.imported: dict[str, str] = {}
        self.declared: set[str] = set()
        self.tokens_used: set[str] = set()
        self.components_used: set[str] = set()

    def add(
        self, rule: str, message: str, hint: str = "", line: Optional[int] = None
    ) -> None:
        key = (rule, message)
        if key not in self._seen:
            self._seen.add(key)
            self.found.append(Violation(rule, message, hint, line))

    def at(self, i: int) -> Optional[Token]:
        return self.tokens[i] if 0 <= i < len(self.tokens) else None

    # ---------- driver ----------

    def run(self) -> ReactReport:
        if len(self.source) > self.policy.max_chars:
            self.add(
                "react_size",
                f"source is {len(self.source)} chars; the limit is {self.policy.max_chars}",
                "split the card up or cut content; one card should be glanceable",
            )
            return self.report()
        try:
            self.tokens = tokenize(self.source)
        except JsSyntaxError as error:
            self.add(
                "react_syntax",
                f"cannot parse the source: {error.message}",
                "send valid JSX/TSX: one default-exported component, no generics on arrow functions",
                error.line,
            )
            return self.report()
        self.structure()
        self.declarations()
        self.imports_exports()
        self.identifiers()
        self.jsx()
        self.properties()
        self.strings()
        self.statements()
        return self.report()

    def report(self) -> ReactReport:
        return ReactReport(
            tuple(self.found),
            tuple(sorted(self.tokens_used)),
            tuple(sorted(self.components_used)),
        )

    # ---------- structure and limits ----------

    def structure(self) -> None:
        toks = self.tokens
        if len(toks) > MAX_TOKENS:
            self.add(
                "react_size",
                f"{len(toks)} tokens; the limit is {MAX_TOKENS}",
                "simplify the card",
            )
        stack: list[str] = []
        depth = 0
        pairs = {")": "(", "]": "[", "}": "{"}
        for t in toks:
            if t.kind == "p" and t.value in ("(", "[", "{", "${"):
                stack.append("{" if t.value == "${" else t.value)
                depth = max(depth, len(stack))
            elif t.kind == "p" and t.value in pairs:
                if not stack or stack.pop() != pairs[t.value]:
                    self.add("react_syntax", f"unbalanced {t.value!r}", "", t.line)
                    return
            elif t.kind == "jsx_open" and t.extra != "self":
                stack.append("<")
                depth = max(depth, len(stack))
            elif t.kind == "jsx_close":
                if not stack or stack.pop() != "<":
                    self.add("react_syntax", f"unbalanced </{t.value}>", "", t.line)
                    return
        if stack:
            self.add("react_syntax", "unclosed bracket or tag", "")
        if depth > MAX_DEPTH:
            self.add(
                "react_complexity",
                f"nesting depth {depth} exceeds {MAX_DEPTH}",
                "pull nested parts out into small components",
            )
        elements = sum(1 for t in toks if t.kind == "jsx_open")
        if elements > MAX_ELEMENTS:
            self.add(
                "react_complexity",
                f"{elements} JSX elements; the limit is {MAX_ELEMENTS}",
                "show less: a card is a glance, not a page",
            )
        functions = sum(
            1 for t in toks if _is(t, "p", "=>") or _is(t, "id", "function")
        )
        if functions > MAX_FUNCTIONS:
            self.add(
                "react_complexity",
                f"{functions} functions; the limit is {MAX_FUNCTIONS}",
            )

    def declarations(self) -> None:
        for i, t in enumerate(self.tokens):
            if t.kind == "id" and t.value in (
                "function",
                "const",
                "let",
                "var",
                "class",
            ):
                nxt = self.at(i + 1)
                if nxt is not None and nxt.kind == "id":
                    self.declared.add(nxt.value)

    # ---------- imports and exports ----------

    def imports_exports(self) -> None:
        toks = self.tokens
        has_default = False
        for i, t in enumerate(toks):
            if (
                t.kind != "id"
                or _is(self.at(i - 1), "p", ".")
                or _is(self.at(i - 1), "p", "?.")
            ):
                continue
            if t.value == "import":
                self.import_at(i)
            elif t.value == "export":
                nxt = self.at(i + 1)
                if _is(nxt, "id", "default"):
                    has_default = True
                elif _is(nxt, "p", "*") or _is(nxt, "p", "{"):
                    self.add(
                        "react_export",
                        "re-exports are not allowed",
                        "export default one component",
                        t.line,
                    )
        if not has_default:
            self.add(
                "react_export",
                "the source has no default export",
                "end with: export default function Card() { ... } (or export default Card)",
            )

    def import_at(self, i: int) -> None:
        toks = self.tokens
        line = toks[i].line
        nxt = self.at(i + 1)
        if _is(nxt, "p", "(") or _is(nxt, "p", "."):
            self.add(
                "react_import",
                "dynamic import() and import.meta are not allowed",
                "import statically from react or the design system",
                line,
            )
            return
        type_only = _is(nxt, "id", "type") and not _is(self.at(i + 2), "id", "from")
        j = i + 1
        names: list[str] = []
        defaults: list[str] = []
        namespace = False
        while (
            j < len(toks) and not _is(toks[j], "id", "from") and toks[j].kind != "str"
        ):
            tj = toks[j]
            if tj.kind == "id" and tj.value != "type":
                before = toks[j - 1]
                after = self.at(j + 1)
                if (
                    _is(before, "p", "{")
                    or _is(before, "p", ",")
                    and self._in_braces(i, j)
                ):
                    if _is(after, "id", "as"):
                        names.append(tj.value)
                        j += 2
                    else:
                        names.append(tj.value)
                elif _is(before, "p", "*") or _is(before, "id", "as"):
                    namespace = True
                else:
                    defaults.append(tj.value)
            elif tj.kind == "p" and tj.value == "*":
                namespace = True
            j += 1
        if j >= len(toks):
            self.add("react_syntax", "import without a source", "", line)
            return
        spec_tok = toks[j + 1] if _is(toks[j], "id", "from") else toks[j]
        if spec_tok.kind != "str":
            self.add("react_syntax", "import source must be a string", "", line)
            return
        spec = spec_tok.value
        if spec == "react":
            if namespace:
                self.add(
                    "react_import",
                    "namespace imports of 'react' are not allowed",
                    "import named hooks",
                    line,
                )
            if not type_only:
                for name in names:
                    if name not in self.policy.hooks:
                        self.add(
                            "react_import",
                            f"{name!r} is not an allowed react import",
                            f"allowed hooks: {sorted(self.policy.hooks)}",
                            line,
                        )
            self.imported.update({n: spec for n in names + defaults})
        elif spec == self.policy.module:
            if namespace:
                self.add(
                    "react_import",
                    f"namespace imports of {spec!r} are not allowed",
                    "import named components",
                    line,
                )
            if defaults and not type_only:
                self.add(
                    "react_import",
                    f"{spec!r} has no default export",
                    "import named components",
                    line,
                )
            if not type_only:
                for name in names:
                    if name not in self.policy.components:
                        self.add(
                            "react_import",
                            f"{name!r} is not a component of the design system",
                            f"available: {sorted(self.policy.components)}",
                            line,
                        )
            self.imported.update({n: spec for n in names})
        else:
            self.add(
                "react_import",
                f"import from {spec!r} is not allowed",
                f"import only from 'react' (hooks) and {self.policy.module!r} (the design system)",
                line,
            )

    def _in_braces(self, start: int, j: int) -> bool:
        depth = 0
        for k in range(start, j):
            if _is(self.tokens[k], "p", "{"):
                depth += 1
            elif _is(self.tokens[k], "p", "}"):
                depth -= 1
        return depth > 0

    # ---------- identifiers ----------

    def identifiers(self) -> None:
        toks = self.tokens
        for i, t in enumerate(toks):
            if t.kind != "id":
                continue
            prev, nxt = self.at(i - 1), self.at(i + 1)
            member = _is(prev, "p", ".") or _is(prev, "p", "?.")
            key = _is(nxt, "p", ":") and (_is(prev, "p", "{") or _is(prev, "p", ","))
            if t.value in FORBIDDEN_IDS and not (
                key and t.value in ("do", "with", "async", "yield", "await", "while")
            ):
                why = FORBIDDEN_IDS[t.value]
                if t.value in ("do", "while"):
                    why = "unbounded loops can hang the card; use map/filter/reduce or a bounded for"
                self.add(
                    "react_forbidden",
                    f"{t.value!r} is not allowed: {why}",
                    "build the card from props and local state only; data comes from the tool's arguments",
                    t.line,
                )
            elif t.value in FORBIDDEN_BARE and not member and not key:
                self.add(
                    "react_forbidden",
                    f"bare {t.value!r} reads a window global",
                    f"rename the variable (for example {t.value}Item)",
                    t.line,
                )
            elif t.value == "new" and not member:
                target = self.at(i + 1)
                if (
                    target is None
                    or target.kind != "id"
                    or target.value not in NEW_ALLOWED
                ):
                    name = target.value if target else "?"
                    self.add(
                        "react_forbidden",
                        f"new {name} is not allowed",
                        f"new is limited to {sorted(NEW_ALLOWED)}",
                        t.line,
                    )
            elif (
                t.value.startswith("use")
                and len(t.value) > 3
                and t.value[3].isupper()
                and t.value not in self.policy.hooks
                and t.value not in self.declared
                and _is(nxt, "p", "(")
                and not member
            ):
                self.add(
                    "react_import",
                    f"{t.value!r} is not an allowed hook",
                    f"allowed hooks: {sorted(self.policy.hooks)}",
                    t.line,
                )
            elif (
                t.value == "React"
                and member is False
                and _is(nxt, "p", ".")
                and _is(self.at(i + 2), "id")
                and self.at(i + 2).value not in ("Fragment", *self.policy.hooks)  # type: ignore[union-attr]
            ):
                self.add("react_import", f"React.{self.at(i + 2).value} is not allowed")  # type: ignore[union-attr]
        # computed member access: no strings or templates, no calls
        for i, t in enumerate(toks):
            if not _is(t, "p", "["):
                continue
            prev = self.at(i - 1)
            if not (
                prev is not None
                and (
                    prev.kind in ("id", "str")
                    and not (
                        prev.kind == "id"
                        and prev.value
                        in ("return", "in", "of", "typeof", "case", "new")
                    )
                    or _is(prev, "p", ")")
                    or _is(prev, "p", "]")
                )
            ):
                continue
            depth, j = 1, i + 1
            while j < len(toks) and depth:
                tj = toks[j]
                if _is(tj, "p", "["):
                    depth += 1
                elif _is(tj, "p", "]"):
                    depth -= 1
                elif tj.kind in ("str", "tpl", "re") or _is(tj, "p", "("):
                    self.add(
                        "react_forbidden",
                        "computed member access with a string, template or call is not allowed",
                        "use dot access (item.name) or an index variable (items[i])",
                        tj.line,
                    )
                    break
                j += 1

    # ---------- statements ----------

    def statements(self) -> None:
        toks = self.tokens
        for i, t in enumerate(toks):
            if t.kind == "id" and t.value == "for" and _is(self.at(i + 1), "p", "("):
                depth, semis, j = 0, 0, i + 1
                while j < len(toks):
                    tj = toks[j]
                    if _is(tj, "p", "("):
                        depth += 1
                    elif _is(tj, "p", ")"):
                        depth -= 1
                        if depth == 0:
                            break
                    elif _is(tj, "p", ";") and depth == 1:
                        semis += 1
                        if semis == 1 and _is(self.at(j + 1), "p", ";"):
                            self.add(
                                "react_forbidden",
                                "a for loop without a condition is unbounded",
                                "use map/filter/reduce or give the loop a condition",
                                t.line,
                            )
                    j += 1

    # ---------- jsx ----------

    def jsx(self) -> None:
        toks = self.tokens
        on_component = False  # the open tag's element is a design-system component
        for i, t in enumerate(toks):
            if t.kind == "jsx_open":
                self.tag(t)
                on_component = bool(t.value) and t.value.split(".")[0][0].isupper()
            elif t.kind == "jsx_attr":
                self.attribute(i, on_component)
            elif t.kind == "jsx_spread":
                # {...props} can carry any attribute, built at run time
                # (dangerouslySetInnerHTML, href, on*): none of the per-attribute
                # rules above could see it.
                self.add(
                    "react_attr",
                    "spreading props into an element ({...x}) is not allowed",
                    "write each attribute out",
                    t.line,
                )

    def tag(self, t: Token) -> None:
        name = t.value
        if name == "":
            return
        root = name.split(".")[0]
        if name in ("React.Fragment", "Fragment"):
            return
        if root[0].isupper():
            if (
                root in self.policy.components
                and self.imported.get(root) == self.policy.module
            ):
                self.components_used.add(root)
            elif root in self.declared and root not in self.imported:
                return
            elif root in self.policy.components:
                self.add(
                    "react_component",
                    f"<{root}> is used but not imported",
                    f"import {{ {root} }} from '{self.policy.module}'",
                    t.line,
                )
            else:
                self.add(
                    "react_component",
                    f"<{root}> is not a design-system component",
                    f"available: {sorted(self.policy.components)}",
                    t.line,
                )
            return
        lowered = name.lower()
        if lowered in FORBIDDEN_TAGS:
            self.add("react_tag", f"<{name}>: {FORBIDDEN_TAGS[lowered]}", "", t.line)
        elif lowered not in INTRINSIC_TAGS:
            self.add(
                "react_tag",
                f"<{name}> is not an allowed element",
                "prefer design-system components; plain elements: div span p ul li button svg ...",
                t.line,
            )

    def attribute(self, i: int, on_component: bool = False) -> None:
        toks = self.tokens
        t = toks[i]
        name, kind = t.value, t.extra
        low = name.lower()
        if low in _BANNED_ATTRS:
            self.add(
                "react_attr",
                f"attribute {name!r} is not allowed: {_BANNED_ATTRS[low]}",
                "",
                t.line,
            )
        elif low in FORBIDDEN_IDS or name in FORBIDDEN_IDS:
            self.add(
                "react_attr",
                f"attribute {name!r} is not allowed: {FORBIDDEN_IDS.get(name, '')}",
                "",
                t.line,
            )
        elif low.startswith("on") and len(name) > 2:
            if kind != "expr":
                self.add(
                    "react_handler",
                    f"{name} must be a function, not a string",
                    f"write {name}={{() => ...}}",
                    t.line,
                )
        elif low == "style" and kind != "expr":
            self.add(
                "react_style",
                "style must be an object",
                "style={{ color: 'var(--text)' }}",
                t.line,
            )
        elif low in _LINK_ATTRS and not (low == "data" and on_component):
            # ``data`` loads a resource only on an element (``<object data=...>``); on a
            # design-system component it is a plain prop (``<BarChart data={rows}/>``)
            value = toks[i + 1].value if kind == "str" else None
            ok = value is not None and (
                value.startswith("#")
                or (low == "src" and value.startswith("data:image/"))
            )
            if not ok:
                self.add(
                    "react_url",
                    f"{name} may only be '#anchor' (or a data:image/ src)",
                    "cards cannot link out or load resources; show the information instead",
                    t.line,
                )
        elif low in _PAINT_ATTRS and kind == "str":
            self.paint(toks[i + 1].value, t.line)
        elif kind == "str":
            pass

    def paint(self, value: str, line: int) -> None:
        low = value.strip().lower()
        if low in ("none", "currentcolor", "inherit", "transparent") or low.startswith(
            ("var(", "url(#")
        ):
            return
        self.add(
            "react_literal",
            f"raw paint value {value!r}",
            "use var(--token) from the design system (or currentColor)",
            line,
        )

    # ---------- properties (style objects) ----------

    def properties(self) -> None:
        toks = self.tokens
        for i, t in enumerate(toks):
            if t.kind not in ("id", "str") or not _is(self.at(i + 1), "p", ":"):
                continue
            if not (_is(self.at(i - 1), "p", "{") or _is(self.at(i - 1), "p", ",")):
                continue
            key = t.value
            is_size = bool(_PROPERTY_KEYS_SIZE.match(key))
            is_color = bool(_PROPERTY_KEYS_COLOR.match(key))
            if not (is_size or is_color or key in _UNITLESS):
                continue
            value = self.at(i + 2)
            if value is None:
                continue
            after = self.at(i + 3)
            if value.kind == "num":
                if (
                    value.value not in ("0", "0.0")
                    and key not in _UNITLESS
                    and not _is(after, "p", "?")
                    and (
                        after is None or after.kind == "p" and after.value in (",", "}")
                    )
                ):
                    self.add(
                        "react_literal",
                        f"raw number {value.value} for {key!r}",
                        "use a spacing/size token: var(--space-2) ...",
                        value.line,
                    )
            elif value.kind in ("str", "tpl"):
                text = value.value
                if value.kind == "tpl":
                    text = "\x00".join(self.quasis(i + 2))
                if _RAW_SIZE.search(re.sub(r"var\([^)]*\)", "", text)) or (
                    value.kind == "tpl"
                    and any(_UNIT_START.match(p) for p in text.split("\x00")[1:])
                ):
                    self.add(
                        "react_literal",
                        f"raw size in {key!r}: {value.value[:40]!r}",
                        "use a spacing/size token: var(--space-2) ...",
                        value.line,
                    )
                if _HEX.search(text) or _COLOR_FN.search(text):
                    self.add(
                        "react_literal",
                        f"raw color in {key!r}: {value.value[:40]!r}",
                        "use var(--token) from the design system",
                        value.line,
                    )
                elif is_color and any(
                    w in _NAMED_COLORS for w in re.findall(r"[a-z]+", text.lower())
                ):
                    self.add(
                        "react_literal",
                        f"named color in {key!r}: {value.value[:40]!r}",
                        "use var(--token) from the design system",
                        value.line,
                    )

    def quasis(self, j: int) -> list[str]:
        """The literal parts of the template literal starting at token ``j``."""
        toks = self.tokens
        parts = [toks[j].value]
        j += 1
        while j < len(toks) and _is(toks[j], "p", "${"):
            depth = 0
            while j < len(toks):
                if toks[j].kind == "p" and toks[j].value in ("{", "${"):
                    depth += 1
                elif _is(toks[j], "p", "}"):
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            j += 1
            if j < len(toks) and toks[j].kind == "tpl":
                parts.append(toks[j].value)
                j += 1
        return parts

    # ---------- strings ----------

    def strings(self) -> None:
        names = STRING_BANNED
        known = self.policy.token_names
        for t in self.tokens:
            if t.kind not in ("str", "tpl", "jsx_text"):
                continue
            text = t.value
            if t.kind == "str" and text.strip() in names:
                self.add(
                    "react_forbidden",
                    f"the string {text.strip()!r} names a forbidden global or property",
                    "do not build property names from strings",
                    t.line,
                )
            if t.kind != "jsx_text":
                if _JS_URL.search(text):
                    self.add(
                        "react_url", "javascript: urls are not allowed", "", t.line
                    )
                if _EXTERNAL.search(text):
                    self.add(
                        "react_url",
                        "external urls are not allowed",
                        "a card cannot load or link to anything; show the information",
                        t.line,
                    )
                if (
                    _CSS_URL.search(text)
                    or _CSS_FETCH.search(text)
                    or "@font-face" in text.lower()
                    or "@import" in text.lower()
                    or "expression(" in text.lower()
                ):
                    self.add(
                        "react_url",
                        "css url(), @import and expression() are not allowed",
                        "",
                        t.line,
                    )
                if _COLOR_FN.search(text) or re.fullmatch(
                    r"\s*#[0-9a-fA-F]{3,8}\s*", text
                ):
                    self.add(
                        "react_literal",
                        f"raw color value {text.strip()[:40]!r}",
                        "use var(--token) from the design system",
                        t.line,
                    )
                for name in _VAR.findall(text):
                    if known and name not in known:
                        self.add(
                            "react_token",
                            f"unknown design token --{name}",
                            f"use only: {sorted(known)}",
                            t.line,
                        )
                    else:
                        self.tokens_used.add(name)


def check_react(source: object, policy: Optional[ReactPolicy] = None) -> ReactReport:
    """Violations (and the tokens and components used) of one TSX/JSX source."""
    if not isinstance(source, str) or not source.strip():
        return ReactReport(
            (Violation("react_source", "source must be a non-empty string"),)
        )
    return _Check(source, policy or ReactPolicy()).run()


def policy_for(
    components: Iterable[str],
    tokens: Iterable[str],
    module: str = DESIGN_MODULE,
) -> ReactPolicy:
    return ReactPolicy(frozenset(components), frozenset(tokens), module)


__all__ = [
    "ALLOWED_HOOKS",
    "DESIGN_MODULE",
    "ReactPolicy",
    "ReactReport",
    "check_react",
    "policy_for",
]
