"""Gates for ``mcp_app`` artifacts: what the host refuses before it serves one.

The spec's own rules (SEP-1865, "UI Resource Format", "Sandbox proxy", "Security
Implications") are enforced as CODE here, plus ours. The real isolation is the
sandboxed iframe and the CSP the host sends (``mcp_apps.csp_header``); this gate is
the early, explained refusal so the agent can repair instead of shipping a View the
sandbox would break, and it is stricter than the sandbox on purpose.

Spec rules: URI/MIME/HTML5 document; ``_meta.ui`` holds only ``csp`` (four domain
lists), ``permissions`` (four names, each ``{}``), ``domain``, ``prefersBorder``; no
undeclared domains (CSP must not be loosened); communication only through the
``postMessage`` bridge.

Ours (the host owns the allow-lists, ``McpAppPolicy``): a declared domain must be an
``https``/``wss`` origin the host pre-approved (default: none); a permission must be
pre-approved (default: none); a ``domain`` only when the host serves it; no ``<base>``, ``<object>``,
``<embed>``, ``<form action>``, ``<meta http-equiv>``; no ``javascript:`` / ``data:``
script / relative URLs (there is no server to resolve them); no ``eval``,
``new Function``, ``importScripts``, ``window.open``, ``top``/``parent`` access other
than ``parent.postMessage``, ``document.domain``, ``document.cookie``; network APIs
only when ``connectDomains`` is declared; every URL literal in script or style must
be a declared origin. The script scan is a lexical heuristic, not a proof: it is
defense in depth beside CSP and the sandbox.
"""

from __future__ import annotations

import dataclasses
import re
from html.parser import HTMLParser
from typing import Iterable, Optional
from urllib.parse import urlsplit

from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.ui.mcp_apps import (
    CSP_FIELDS,
    PERMISSION_NAMES,
    McpAppSpec,
)

_BAD_DOMAIN_CHARS = re.compile(r"[;\r\n'\" \t]")
_ORIGIN = re.compile(
    r"^(https|wss)://(\*\.)?[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:\d{1,5})?$"
)
_URL_LITERAL = re.compile(r"""(?:https?|wss?)://[^\s"'`<>)\\]+""", re.I)
_CSS_URL = re.compile(r"url\(\s*['\"]?([^'\")\s]+)", re.I)
_CSS_IMPORT = re.compile(r"@import\s+(?:url\(\s*)?['\"]?([^'\")\s;]+)", re.I)
#: harmless URL literals (XML namespaces)
_NAMESPACES = frozenset({"www.w3.org"})
FORBIDDEN_TAGS = {
    "object": "plugins are blocked (object-src 'none')",
    "embed": "plugins are blocked (object-src 'none')",
    "applet": "plugins are blocked (object-src 'none')",
    "base": "base-uri is fixed by the host",
}
URL_ATTRS = {
    "script": ("src",),
    "img": ("src", "srcset"),
    "link": ("href",),
    "audio": ("src",),
    "video": ("src", "poster"),
    "source": ("src", "srcset"),
    "track": ("src",),
    "iframe": ("src",),
    "frame": ("src",),
    "a": ("href",),
    "area": ("href",),
    "form": ("action",),
    "input": ("formaction",),
    "button": ("formaction",),
}
_SCRIPT_RULES = (
    (re.compile(r"\beval\s*\("), "eval()"),
    (re.compile(r"\bnew\s+Function\b|\bFunction\s*\("), "the Function constructor"),
    (re.compile(r"\bimportScripts\s*\("), "importScripts()"),
    (re.compile(r"\bwindow\s*\.\s*open\s*\("), "window.open() (use ui/open-link)"),
    (re.compile(r"\bdocument\s*\.\s*domain\b"), "document.domain"),
    (re.compile(r"\bdocument\s*\.\s*cookie\b"), "document.cookie"),
    (
        re.compile(r"\b(?:window\s*\.\s*)?top\s*\.\s*(?:location|document)\b"),
        "top.location / top.document",
    ),
    (
        re.compile(r"\bparent\s*\.\s*(?:location|document|frames)\b"),
        "parent.location / parent.document (only parent.postMessage is allowed)",
    ),
)
_NETWORK = re.compile(
    r"\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bEventSource\b|\bsendBeacon\b"
)


@dataclasses.dataclass(frozen=True)
class McpAppPolicy:
    """What the HOST allows an app to ask for. The default allows nothing outside the
    document itself."""

    allowed_connect: tuple[str, ...] = ()
    allowed_resource: tuple[str, ...] = ()
    allowed_frame: tuple[str, ...] = ()
    allowed_base: tuple[str, ...] = ()
    allowed_permissions: tuple[str, ...] = ()
    allow_open_links: bool = False
    #: dedicated sandbox origins (``_meta.ui.domain``) this host serves: exact hostnames or
    #: ``*.suffix``. The spec leaves the format to each host; default: none.
    allowed_domains: tuple[str, ...] = ()
    #: display modes the host can give a View (``HostContext.availableDisplayModes``)
    display_modes: tuple[str, ...] = ("inline",)
    max_html_chars: int = 200_000
    max_message_chars: int = 2_000
    max_messages: int = 5
    max_message_bytes: int = 100_000

    def allowed(self, field: str) -> tuple[str, ...]:
        return {
            "connectDomains": self.allowed_connect,
            "resourceDomains": self.allowed_resource,
            "frameDomains": self.allowed_frame,
            "baseUriDomains": self.allowed_base,
        }[field]


def _domain_allowed(domain: str, allowed: Iterable[str]) -> bool:
    host = domain.lower()
    if not re.fullmatch(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?", host):
        return False
    for item in allowed:
        pattern = item.lower()
        if pattern.startswith("*."):
            if host.endswith(pattern[1:]) and host != pattern[2:]:
                return True
        elif host == pattern:
            return True
    return False


def origin_matches(url: str, domains: Iterable[str]) -> bool:
    """Is the origin of ``url`` covered by a declared domain (``https://host``,
    ``https://*.host``, ``wss://host``)?"""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if not parts.scheme or not parts.hostname:
        return False
    host = parts.hostname.lower()
    for domain in domains:
        scheme, _, rest = domain.partition("://")
        if scheme.lower() != parts.scheme.lower():
            # https resources may also be fetched over wss when the host is declared
            continue
        want, _, port = rest.partition(":")
        if port and str(parts.port or "") != port:
            continue
        if want.startswith("*."):
            if host.endswith(want[1:]) and host != want[2:]:
                return True
        elif host == want.lower():
            return True
    return False


class _Scan(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str], Optional[int]]] = []
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self.inline_styles: list[str] = []
        self.doctype = False
        self._in: Optional[str] = None
        self._buffer: list[str] = []
        self.has_html = False

    def handle_decl(self, decl: str) -> None:
        if decl.strip().lower().startswith("doctype html"):
            self.doctype = True

    def handle_starttag(self, tag: str, attrs: list) -> None:
        values = {k.lower(): (v or "") for k, v in attrs}
        self.tags.append((tag, values, self.getpos()[0]))
        if tag == "html":
            self.has_html = True
        if "style" in values:
            self.inline_styles.append(values["style"])
        if tag in ("script", "style"):
            self._in, self._buffer = tag, []

    handle_startendtag = handle_starttag

    def handle_data(self, data: str) -> None:
        if self._in:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == self._in:
            text = "".join(self._buffer)
            (self.scripts if tag == "script" else self.styles).append(text)
            self._in = None


def _v(
    rule: str, message: str, hint: str = "", line: Optional[int] = None
) -> Violation:
    return Violation(rule, message, hint, line)


def check_meta(spec: McpAppSpec, policy: McpAppPolicy) -> list[Violation]:
    found: list[Violation] = []
    if spec.extra:
        found.append(
            _v(
                "mcp_app_meta",
                f"unknown fields {list(spec.extra)}",
                "allowed: html, csp, permissions, prefersBorder, domain, tools, description",
            )
        )
    if spec.domain and not _domain_allowed(spec.domain, policy.allowed_domains):
        found.append(
            _v(
                "mcp_app_domain",
                f"domain {spec.domain!r} is not served by this host",
                "the dedicated origin format is host-defined (spec): omit 'domain' "
                f"unless the host lists it ({list(policy.allowed_domains) or 'none'})",
            )
        )
    for field, domains in spec.csp.items():
        if field not in CSP_FIELDS:
            found.append(
                _v(
                    "mcp_app_csp",
                    f"csp.{field} is not a CSP field",
                    f"use {list(CSP_FIELDS)}",
                )
            )
            continue
        allowed = policy.allowed(field)
        for domain in domains:
            if _BAD_DOMAIN_CHARS.search(domain) or not _ORIGIN.match(domain.lower()):
                found.append(
                    _v(
                        "mcp_app_csp",
                        f"csp.{field}: {domain!r} is not an https:// or wss:// origin",
                        "give an origin like https://api.example.com or https://*.example.com "
                        "(no paths, quotes, spaces or semicolons)",
                    )
                )
            elif domain.lower() not in {a.lower() for a in allowed}:
                found.append(
                    _v(
                        "mcp_app_csp",
                        f"csp.{field}: {domain!r} is not approved by this host",
                        f"approved: {list(allowed) or 'none'}; the CSP is never loosened",
                    )
                )
    for name, value in spec.permissions.items():
        if name not in PERMISSION_NAMES:
            found.append(
                _v(
                    "mcp_app_permission",
                    f"unknown permission {name!r}",
                    f"use {list(PERMISSION_NAMES)}",
                )
            )
        elif value not in ({}, None):
            found.append(_v("mcp_app_permission", f"permissions.{name} must be {{}}"))
        elif name not in policy.allowed_permissions:
            found.append(
                _v(
                    "mcp_app_permission",
                    f"permission {name!r} is not granted by this host",
                    f"granted: {list(policy.allowed_permissions) or 'none'}; feature-detect instead",
                )
            )
    return found


def _declared(spec: McpAppSpec, *fields: str) -> list[str]:
    return [d for f in fields for d in spec.csp.get(f, ())]


def _url_problem(tag: str, attr: str, url: str, spec: McpAppSpec) -> Optional[str]:
    url = url.strip()
    if not url or url.startswith("#"):
        return None
    low = url.lower()
    if (
        low.startswith("javascript:")
        or low.startswith("blob:")
        or low.startswith("vbscript:")
    ):
        return f"{tag}[{attr}] uses a {low.split(':')[0]}: URL"
    if low.startswith("data:"):
        return (
            None
            if tag in ("img", "audio", "video", "source", "track")
            else f"{tag}[{attr}] may not use data:"
        )
    if tag in ("a", "area"):
        return f"{tag}[{attr}] navigates away; use the ui/open-link request"
    if tag in ("form",) or attr == "formaction":
        return f"{tag}[{attr}] submits somewhere; handle input in script"
    if tag in ("iframe", "frame"):
        return (
            None
            if origin_matches(url, _declared(spec, "frameDomains"))
            else (f"{tag}[src] {url!r} is not in csp.frameDomains")
        )
    if not re.match(r"^[a-z][a-z0-9+.-]*://", low):
        return f"{tag}[{attr}] {url!r} is relative: there is no server to resolve it against"
    if origin_matches(url, _declared(spec, "resourceDomains")):
        return None
    return f"{tag}[{attr}] {url!r} is not in csp.resourceDomains"


def _srcset_urls(value: str) -> list[str]:
    return [p.strip().split()[0] for p in value.split(",") if p.strip()]


def check_html(spec: McpAppSpec, policy: McpAppPolicy) -> list[Violation]:
    found: list[Violation] = []
    html = spec.html
    if len(html) > policy.max_html_chars:
        return [
            _v(
                "mcp_app_html",
                f"html is {len(html)} chars; at most {policy.max_html_chars}",
            )
        ]
    scan = _Scan()
    try:
        scan.feed(html)
        scan.close()
    except Exception as error:  # the lenient parser rarely raises
        return [_v("mcp_app_html", f"html could not be parsed: {error}")]
    if not scan.doctype or not scan.has_html:
        found.append(
            _v(
                "mcp_app_html",
                "the resource must be a complete HTML5 document",
                "start with <!DOCTYPE html> and include <html>, <head>, <body>",
            )
        )
    for tag, attrs, line in scan.tags:
        if tag in FORBIDDEN_TAGS:
            found.append(
                _v(
                    "mcp_app_tag",
                    f"<{tag}> is not allowed: {FORBIDDEN_TAGS[tag]}",
                    line=line,
                )
            )
        if tag == "meta" and attrs.get("http-equiv", "").lower() in (
            "refresh",
            "content-security-policy",
            "set-cookie",
        ):
            found.append(
                _v(
                    "mcp_app_tag",
                    f"<meta http-equiv={attrs['http-equiv']!r}> is not allowed",
                    line=line,
                )
            )
        if tag == "link" and attrs.get("rel", "").lower() not in ("stylesheet", "icon"):
            found.append(
                _v(
                    "mcp_app_tag",
                    f"<link rel={attrs.get('rel')!r}> is not allowed",
                    "only stylesheet",
                    line,
                )
            )
        for attr in URL_ATTRS.get(tag, ()):
            if attr not in attrs:
                continue
            urls = _srcset_urls(attrs[attr]) if attr == "srcset" else [attrs[attr]]
            for url in urls:
                problem = _url_problem(tag, attr, url, spec)
                if problem:
                    found.append(_v("mcp_app_url", problem, line=line))
        if tag == "iframe" and not spec.csp.get("frameDomains"):
            found.append(
                _v(
                    "mcp_app_tag",
                    "<iframe> needs csp.frameDomains (frame-src is 'none')",
                    line=line,
                )
            )
    styles = scan.styles + scan.inline_styles
    for text in styles:
        for url in _CSS_URL.findall(text) + _CSS_IMPORT.findall(text):
            if url.startswith(("data:", "#")):
                continue
            if not origin_matches(url, _declared(spec, "resourceDomains")):
                found.append(
                    _v(
                        "mcp_app_url",
                        f"style url {url!r} is not in csp.resourceDomains",
                    )
                )
    found += _check_scripts(scan.scripts, spec)
    return found


def _check_scripts(scripts: list[str], spec: McpAppSpec) -> list[Violation]:
    found: list[Violation] = []
    connect = _declared(spec, "connectDomains")
    allowed = connect + _declared(spec, "resourceDomains", "frameDomains")
    for text in scripts:
        for pattern, label in _SCRIPT_RULES:
            if pattern.search(text):
                found.append(
                    _v(
                        "mcp_app_script",
                        f"script uses {label}",
                        "use the postMessage bridge",
                    )
                )
        if not connect and _NETWORK.search(text):
            found.append(
                _v(
                    "mcp_app_script",
                    "script uses a network API but csp.connectDomains is empty",
                    "declare an approved origin, or call tools through the bridge (tools/call)",
                )
            )
        for url in _URL_LITERAL.findall(text):
            host = urlsplit(url).hostname or ""
            if host in _NAMESPACES:
                continue
            if not origin_matches(url, allowed):
                found.append(
                    _v(
                        "mcp_app_script",
                        f"script mentions {url!r}, which is not a declared origin",
                    )
                )
    return found


def check(
    spec: McpAppSpec,
    policy: Optional[McpAppPolicy] = None,
    known_tools: Optional[Iterable[str]] = None,
) -> list[Violation]:
    """Every violation (with its fix) of an app against the host policy."""
    policy = policy or McpAppPolicy()
    found = check_meta(spec, policy) + check_html(spec, policy)
    if known_tools is not None:
        known = set(known_tools)
        for name in spec.tools:
            if name not in known:
                found.append(
                    _v(
                        "mcp_app_tools",
                        f"tools: {name!r} is not an active tool",
                        f"callable by the View: {sorted(known) or 'none'}",
                    )
                )
    return found


__all__ = [
    "FORBIDDEN_TAGS",
    "McpAppPolicy",
    "check",
    "check_html",
    "check_meta",
    "origin_matches",
]
