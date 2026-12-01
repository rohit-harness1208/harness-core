"""What an external tool declares, and the pure checks on every request it makes.

A tool that reaches another system declares (inside its content hash, so an
approval covers it): the ``hosts`` it may reach, the NAME of one ``credential``
(never a value), its ``operations`` (method + path template + whether it
writes + an optional read-back) and ``fixtures`` (canned replies the gate's
tests use instead of a network). At run time the sandbox has no network; each
``io.request`` is one JSON line the host checks here before anything leaves:
paths only, no traversal, no forbidden headers, and a declared method and path
template. Everything is pure and stdlib-only (ported from harness-next
``checkIoRequest`` and ``requestAllowed``).
"""

from __future__ import annotations

import dataclasses
import ipaddress
import re
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import InvalidRequest
from control_plane.agent.adaptive.domain.schema import canonical_json

METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"})
SAFE_METHODS = frozenset({"GET", "HEAD"})
#: Headers a tool may never set (the host owns identity, auth and routing).
FORBIDDEN_HEADERS = frozenset(
    {
        "authorization", "proxy-authorization", "cookie", "set-cookie", "host",
        "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip",
        "forwarded", "via", "x-api-key", "api-key", "x-auth-token",
        "idempotency-key", "content-length", "transfer-encoding", "connection",
        "upgrade", "te", "trailer", "expect",
    }
)  # fmt: skip
MAX_PATH = 512
MAX_QUERY_ITEMS = 20
MAX_HEADERS = 10
MAX_BODY_CHARS = 100_000
MAX_HOSTS = 3
MAX_OPERATIONS = 20
MAX_FIXTURES = 40

HOST = re.compile(
    r"^(?=.{1,253}(?::\d{1,5})?$)[a-z0-9]([a-z0-9\-]{0,61}[a-z0-9])?"
    r"(\.[a-z0-9]([a-z0-9\-]{0,61}[a-z0-9])?)*(:\d{1,5})?$"
)
CREDENTIAL_NAME = re.compile(r"^[a-z][a-z0-9_.\-]{1,63}$")
OP_NAME = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_SEGMENT = re.compile(r"^[A-Za-z0-9._~\-]+$")
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_.]*)\}")
_ENCODED_DANGER = re.compile(r"%(2e|2f|5c|00|0a|0d)", re.I)
_HEADER_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9\-]{0,63}$")
_PRINTABLE = re.compile(r"^[\x20-\x7e]*$")


@dataclasses.dataclass(frozen=True)
class Refusal:
    """A request the host will not make, with a model-actionable reason."""

    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclasses.dataclass(frozen=True)
class IoRequestView:
    """The pure view of a request (the sandbox's ``IoRequest`` without the
    import: the domain knows nothing of connectors)."""

    method: str
    path: str
    query: Mapping[str, str] = dataclasses.field(default_factory=dict)
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    body: Any = None
    host: str = ""


# ---------- declarations ----------


@dataclasses.dataclass(frozen=True)
class Readback:
    """How to prove a write landed: one GET, with ``{idempotency_key}`` and
    ``{body.<field>}`` / ``{path.<param>}`` placeholders; ``contains`` strings
    (rendered the same way) must all appear in the reply body for ``applied``.
    ``absence_proves`` (the author's claim, visible to the approver) lets a
    clean read without the evidence settle as ``not_applied``; without it a
    missing record stays ``may_have_applied`` (a ghost request may still land)."""

    path: str
    contains: tuple[str, ...]
    query: Mapping[str, str] = dataclasses.field(default_factory=dict)
    absence_proves: bool = False

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"path": self.path, "contains": list(self.contains)}
        if self.query:
            body["query"] = dict(self.query)
        if self.absence_proves:
            body["absence_proves"] = True
        return body


@dataclasses.dataclass(frozen=True)
class IoOperation:
    name: str
    method: str
    path: str
    write: bool = False
    readback: Optional[Readback] = None

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.path.strip("/").split("/")) if self.path != "/" else ()

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": self.name,
            "method": self.method,
            "path": self.path,
        }
        if self.write:
            body["write"] = True
        if self.readback is not None:
            body["readback"] = self.readback.to_dict()
        return body


@dataclasses.dataclass(frozen=True)
class Fixture:
    """A canned reply the gate's tests use (the gate never touches a network)."""

    method: str
    path: str
    status: int = 200
    body: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "path": self.path,
            "status": self.status,
            "body": self.body,
        }


@dataclasses.dataclass(frozen=True)
class IoDecl:
    hosts: tuple[str, ...] = ()
    credential: str = ""
    operations: tuple[IoOperation, ...] = ()
    fixtures: tuple[Fixture, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.hosts or self.credential or self.operations or self.fixtures)

    @property
    def writes(self) -> bool:
        return any(op.write or op.method not in SAFE_METHODS for op in self.operations)

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self.hosts:
            body["hosts"] = list(self.hosts)
        if self.credential:
            body["credential"] = self.credential
        if self.operations:
            body["operations"] = [op.to_dict() for op in self.operations]
        if self.fixtures:
            body["fixtures"] = [f.to_dict() for f in self.fixtures]
        return body

    def canonical(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def parse(cls, raw: Any) -> IoDecl:
        """Build from a request's ``io`` object; ``InvalidRequest`` says what is wrong."""
        if raw in (None, {}):
            return cls()
        if not isinstance(raw, Mapping):
            raise InvalidRequest("io must be an object")
        unknown = set(raw) - {"hosts", "credential", "operations", "fixtures"}
        if unknown:
            raise InvalidRequest(
                f"io has unknown fields {sorted(unknown)}",
                hint="io is {hosts, credential, operations, fixtures}",
            )
        hosts = raw.get("hosts", [])
        if (
            not isinstance(hosts, list)
            or len(hosts) > MAX_HOSTS
            or not all(isinstance(h, str) and HOST.match(h) for h in hosts)
        ):
            raise InvalidRequest(
                "io.hosts must be up to "
                f"{MAX_HOSTS} lowercase host names (no scheme, no path)",
                hint='e.g. ["api.example.com"]',
            )
        credential = raw.get("credential", "")
        if credential and not (
            isinstance(credential, str) and CREDENTIAL_NAME.match(credential)
        ):
            raise InvalidRequest(
                "io.credential must be a credential NAME (never a value)",
                hint="lowercase letters, digits, underscore, dot, dash",
            )
        ops_raw = raw.get("operations", [])
        if not isinstance(ops_raw, list) or len(ops_raw) > MAX_OPERATIONS:
            raise InvalidRequest(
                f"io.operations must be a list of up to {MAX_OPERATIONS}"
            )
        operations = tuple(_parse_operation(o) for o in ops_raw)
        names = [o.name for o in operations]
        if len(set(names)) != len(names):
            raise InvalidRequest("io.operations names must be unique")
        fixtures_raw = raw.get("fixtures", [])
        if not isinstance(fixtures_raw, list) or len(fixtures_raw) > MAX_FIXTURES:
            raise InvalidRequest(f"io.fixtures must be a list of up to {MAX_FIXTURES}")
        fixtures = tuple(_parse_fixture(f) for f in fixtures_raw)
        return cls(
            hosts=tuple(sorted(set(hosts))),
            credential=credential or "",
            operations=operations,
            fixtures=fixtures,
        )


def _parse_template(path: Any, what: str) -> str:
    if not isinstance(path, str) or not path.startswith("/") or len(path) > MAX_PATH:
        raise InvalidRequest(f"{what} must be a path starting with '/'")
    reason = _path_problem(_PLACEHOLDER.sub("x", path))
    if reason:
        raise InvalidRequest(f"{what} {path!r}: {reason}")
    return path


def _parse_operation(raw: Any) -> IoOperation:
    if not isinstance(raw, Mapping):
        raise InvalidRequest("each io operation must be an object")
    unknown = set(raw) - {"name", "method", "path", "write", "readback"}
    if unknown:
        raise InvalidRequest(f"io operation has unknown fields {sorted(unknown)}")
    name, method = raw.get("name"), raw.get("method")
    if not isinstance(name, str) or not OP_NAME.match(name):
        raise InvalidRequest(f"io operation name {name!r} is not valid")
    if method not in METHODS:
        raise InvalidRequest(
            f"io operation {name!r}: method must be one of {sorted(METHODS)}"
        )
    path = _parse_template(raw.get("path"), f"io operation {name!r} path")
    write = bool(raw.get("write", method not in SAFE_METHODS))
    if method not in SAFE_METHODS and not write:
        raise InvalidRequest(
            f"io operation {name!r}: a {method} operation is a write; "
            "do not set write=false"
        )
    readback = None
    if raw.get("readback") is not None:
        rb = raw["readback"]
        if not isinstance(rb, Mapping) or set(rb) - {
            "path",
            "contains",
            "query",
            "absence_proves",
        }:
            raise InvalidRequest(
                f"io operation {name!r}: readback is {{path, contains, query?, absence_proves?}}"
            )
        contains = rb.get("contains")
        if (
            not isinstance(contains, list)
            or not contains
            or not all(isinstance(c, str) and c for c in contains)
        ):
            raise InvalidRequest(
                f"io operation {name!r}: readback.contains must be a non-empty list of strings"
            )
        query = rb.get("query", {})
        if not isinstance(query, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in query.items()
        ):
            raise InvalidRequest(
                f"io operation {name!r}: readback.query must map strings"
            )
        readback = Readback(
            _parse_template(rb.get("path"), f"io operation {name!r} readback path"),
            tuple(contains),
            dict(query),
            bool(rb.get("absence_proves", False)),
        )
    if readback is not None and not write:
        raise InvalidRequest(f"io operation {name!r}: only a write has a readback")
    return IoOperation(name, method, path, write, readback)


def _parse_fixture(raw: Any) -> Fixture:
    if not isinstance(raw, Mapping) or set(raw) - {"method", "path", "status", "body"}:
        raise InvalidRequest("each fixture is {method, path, status?, body?}")
    method, status = raw.get("method"), raw.get("status", 200)
    if method not in METHODS:
        raise InvalidRequest("fixture method is not valid")
    if not isinstance(status, int) or not 100 <= status <= 599:
        raise InvalidRequest("fixture status must be an HTTP status")
    path = raw.get("path")
    if not isinstance(path, str) or not path.startswith("/"):
        raise InvalidRequest("fixture path must start with '/'")
    try:
        canonical_json(raw.get("body"))
    except (TypeError, ValueError) as error:
        raise InvalidRequest(f"fixture body is not JSON: {error}") from error
    return Fixture(method, path, status, raw.get("body"))


# ---------- the request check ----------


def _path_problem(path: str) -> str:
    if not path.startswith("/"):
        return "must start with '/'"
    if "://" in path or path.startswith("//") or "//" in path:
        return "must be a path, not a URL, and have no empty segments"
    if "?" in path or "#" in path:
        return "put the query in `query`, not in the path"
    if "\\" in path or re.search(r"[\x00-\x1f\x7f]", path):
        return "has forbidden characters"
    if _ENCODED_DANGER.search(path):
        return "has an encoded dot, slash, backslash or control character"
    if any(segment in ("..", ".") for segment in path.split("/")):
        return "has '.' or '..' segments"
    if re.search(r"[^\x21-\x7e]", path):
        return "must be printable ASCII without spaces"
    return ""


def path_problem(path: str) -> str:
    """Why ``path`` is not a clean path ('' when it is)."""
    return _path_problem(path)


def match_template(
    template_segments: tuple[str, ...], path: str
) -> Optional[dict[str, str]]:
    """Path params when ``path`` fits the template (``{id}`` is one safe
    segment), else None."""
    parts = tuple(path.strip("/").split("/")) if path != "/" else ()
    if len(parts) != len(template_segments):
        return None
    params: dict[str, str] = {}
    for want, got in zip(template_segments, parts):
        found = _PLACEHOLDER.fullmatch(want)
        if found:
            if not _SEGMENT.match(got):
                return None
            params[found.group(1)] = got
        elif want != got:
            return None
    return params


def check_request(
    request: IoRequestView, decl: IoDecl
) -> tuple[IoOperation, dict[str, str]] | Refusal:
    """Refuse anything that is not a declared operation on a declared host with
    clean path, query, headers and body; otherwise the matched operation and
    its path params."""
    method = request.method.upper() if isinstance(request.method, str) else ""
    if method not in METHODS:
        return Refusal("bad_method", f"method {request.method!r} is not allowed")
    if not isinstance(request.path, str) or len(request.path) > MAX_PATH:
        return Refusal("bad_path", "path is missing or too long")
    reason = _path_problem(request.path)
    if reason:
        return Refusal("bad_path", f"path {reason}")
    if request.host and request.host not in decl.hosts:
        return Refusal(
            "host_not_declared",
            f"host {request.host!r} is not one the tool declared: {list(decl.hosts)}",
        )
    if not request.host and len(decl.hosts) != 1:
        return Refusal("host_required", "name the host: the tool declares several")
    if len(request.query) > MAX_QUERY_ITEMS or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in request.query.items()
    ):
        return Refusal("bad_query", "query must be a small map of strings")
    headers = request.headers or {}
    if len(headers) > MAX_HEADERS:
        return Refusal("bad_headers", f"at most {MAX_HEADERS} headers")
    for name, value in headers.items():
        if not isinstance(name, str) or not _HEADER_NAME.match(name):
            return Refusal("bad_headers", f"header name {name!r} is not valid")
        if name.lower() in FORBIDDEN_HEADERS:
            return Refusal(
                "forbidden_header",
                f"header {name!r} is set by the host, not the tool",
            )
        if (
            not isinstance(value, str)
            or not _PRINTABLE.match(value)
            or len(value) > 512
        ):
            return Refusal("bad_headers", f"header {name!r} has a bad value")
    if request.body is not None:
        try:
            if len(canonical_json(request.body)) > MAX_BODY_CHARS:
                return Refusal("body_too_large", f"body over {MAX_BODY_CHARS} chars")
        except (TypeError, ValueError):
            return Refusal("bad_body", "body must be JSON")
    for op in decl.operations:
        if op.method != method:
            continue
        params = match_template(op.segments, request.path)
        if params is not None:
            return op, params
    return Refusal(
        "operation_not_declared",
        f"{method} {request.path} matches no declared operation",
    )


# ---------- hosts (SSRF, the pure part) ----------


_SITE_LOCAL = ipaddress.ip_network("fec0::/10")


def private_address(value: str) -> bool:
    """True for loopback, private, link-local, multicast, reserved, unspecified
    and cloud-metadata addresses (and for anything that is not an address)."""
    try:
        address = ipaddress.ip_address(value.strip("[]"))
    except ValueError:
        return True
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return (
        not address.is_global  # also carrier-grade NAT 100.64/10 (cloud metadata)
        or (isinstance(address, ipaddress.IPv6Address) and address in _SITE_LOCAL)
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
        or str(address) in ("169.254.169.254", "fd00:ec2::254")
    )


def split_host(host: str) -> tuple[str, Optional[int]]:
    name, _, port = host.partition(":")
    return name, int(port) if port else None


def render(template: str, values: Mapping[str, str]) -> str:
    """Fill ``{name}`` placeholders (dotted names allowed: ``body.ref``)."""
    return re.sub(
        r"\{([a-z_][a-z0-9_.]*)\}",
        lambda m: values.get(m.group(1), m.group(0)),
        template,
    )


__all__ = [
    "FORBIDDEN_HEADERS",
    "Fixture",
    "IoDecl",
    "IoOperation",
    "IoRequestView",
    "METHODS",
    "Readback",
    "Refusal",
    "SAFE_METHODS",
    "check_request",
    "match_template",
    "path_problem",
    "private_address",
    "render",
    "split_host",
]
