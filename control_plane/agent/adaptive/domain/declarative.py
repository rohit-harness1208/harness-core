"""Declarative UI: a client's component catalog and the surfaces built from it.

The client owns a trusted catalog (component names, prop schemas, slots, event
props); the agent only *picks from it*. A surface is a flat list of catalog
components (one ``root``), a small data model that props bind to, and a table of
named actions. There is nothing to execute: validation is structural, every
refusal names the rule and the fix so a model can repair it, and size and depth
are bounded. Pure stdlib (shape follows A2UI's surfaces and catalogs; the wire
adapter is ``ui/a2ui.py``).

Canonical surface (what is stored, hashed and shipped)::

    {"catalog": "<catalog id>",
     "components": [{"id": "root", "component": "Card", "props": {"title": "Q3"},
                     "slots": {"children": ["s1"]},
                     "actions": {}},
                    {"id": "s1", "component": "Stat",
                     "props": {"label": "Total", "value": {"path": "/total"}}}],
     "data": {"total": 42},
     "actions": {"more": {"kind": "message", "text": "Show more detail"}}}

Authoring shapes accepted (``normalize``): the canonical one, or a nested tree
``{"root": {"component": ..., "props": {...}, "children": [nodes], "slots":
{name: [nodes]}}, "data": {...}, "actions": {...}}`` where ``id`` is optional.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import InvalidRequest
from control_plane.agent.adaptive.domain.report import Violation

PROP_TYPES = ("string", "number", "integer", "boolean", "array", "object", "any")
ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
ACTION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
DEFAULT_SLOT = "children"
ROOT_ID = "root"
NODE_FIELDS = frozenset({"id", "component", "props", "slots", "actions"})
ACTION_KINDS = ("message", "tool")
#: the meta-tool and anything that could reach approval are never an action target
FORBIDDEN_TOOLS = frozenset({"tool"})


@dataclasses.dataclass(frozen=True)
class Limits:
    max_nodes: int = 200
    max_depth: int = 8
    max_chars: int = 40_000
    max_string: int = 2_000
    max_array: int = 200
    max_data_chars: int = 20_000
    max_actions: int = 20
    max_action_text: int = 500


LIMITS = Limits()


class DeclarativeError(InvalidRequest):
    """A surface or a patch operation is malformed."""

    code = "surface_error"


# ---------------------------------------------------------------- catalog


@dataclasses.dataclass(frozen=True)
class PropSpec:
    name: str
    type: str = "any"
    required: bool = False
    enum: tuple[Any, ...] = ()
    max_length: Optional[int] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    description: str = ""


@dataclasses.dataclass(frozen=True)
class SlotSpec:
    name: str
    #: most children (None: no limit beyond the surface's)
    max: Optional[int] = None
    #: component names allowed here (empty: any catalog component)
    accepts: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ComponentSpec:
    name: str
    props: tuple[PropSpec, ...] = ()
    slots: tuple[SlotSpec, ...] = ()
    #: props that carry a named action (``onPress`` ...)
    events: tuple[str, ...] = ()
    description: str = ""

    def prop(self, name: str) -> Optional[PropSpec]:
        return next((p for p in self.props if p.name == name), None)

    def slot(self, name: str) -> Optional[SlotSpec]:
        return next((s for s in self.slots if s.name == name), None)


@dataclasses.dataclass(frozen=True)
class Catalog:
    id: str = ""
    components: tuple[ComponentSpec, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.components

    def get(self, name: str) -> Optional[ComponentSpec]:
        return next((c for c in self.components if c.name == name), None)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.components)

    @classmethod
    def from_raw(cls, raw: Any) -> Optional[Catalog]:
        """Parse the client's catalog; anything malformed is skipped (never an
        error). ``None`` when no usable component is left."""
        if not isinstance(raw, Mapping):
            return None
        items = raw.get("components")
        specs: list[ComponentSpec] = []
        for item in items if isinstance(items, list) else ():
            spec = _component(item)
            if spec is not None and spec.name not in {s.name for s in specs}:
                specs.append(spec)
        if not specs:
            return None
        ident = raw.get("id") or raw.get("catalogId") or raw.get("catalog_id")
        return cls(str(ident).strip() if ident else "catalog", tuple(specs))

    def describe(self) -> str:
        lines = [
            f"Component catalog '{self.id}' (the only components a surface may use):"
        ]
        for spec in self.components:
            props = ", ".join(_prop_text(p) for p in spec.props) or "no props"
            extra = []
            if spec.slots:
                extra.append(
                    "slots "
                    + ", ".join(
                        s.name + (f"[{'|'.join(s.accepts)}]" if s.accepts else "")
                        for s in spec.slots
                    )
                )
            if spec.events:
                extra.append("events " + ", ".join(spec.events))
            tail = f" ({'; '.join(extra)})" if extra else ""
            note = f" - {spec.description}" if spec.description else ""
            lines.append(f"- {spec.name}: {props}{tail}{note}")
        return "\n".join(lines)


def _prop_text(prop: PropSpec) -> str:
    kind = "|".join(repr(v) for v in prop.enum) if prop.enum else prop.type
    return f"{prop.name}{'' if prop.required else '?'}: {kind}"


def _prop(name: str, raw: Any) -> Optional[PropSpec]:
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if isinstance(raw, str):
        return PropSpec(name, raw if raw in PROP_TYPES else "any")
    if not isinstance(raw, Mapping):
        return PropSpec(name)
    enum = raw.get("enum")
    kind = raw.get("type")
    if not isinstance(kind, str) or kind not in PROP_TYPES:
        kind = "string" if isinstance(enum, list) and enum else "any"

    def number(key: str) -> Optional[float]:
        value = raw.get(key)
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        return float(value) if ok else None

    length = raw.get("maxLength", raw.get("max_length"))
    return PropSpec(
        name,
        kind,
        bool(raw.get("required", False)),
        tuple(enum) if isinstance(enum, list) else (),
        int(length)
        if isinstance(length, int) and not isinstance(length, bool)
        else None,
        number("minimum"),
        number("maximum"),
        str(raw.get("description", ""))[:200],
    )


def _component(item: Any) -> Optional[ComponentSpec]:
    if isinstance(item, str):
        item = {"name": item}
    if not isinstance(item, Mapping):
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    props_raw = item.get("props")
    props: list[PropSpec] = []
    if isinstance(props_raw, Mapping):
        found = [_prop(k, v) for k, v in props_raw.items()]
    elif isinstance(props_raw, list):
        found = [
            _prop(p["name"], p)
            if isinstance(p, Mapping) and "name" in p
            else _prop(p, None)
            for p in props_raw
        ]
    else:
        found = []
    props = [p for p in found if p is not None]
    slots_raw = item.get("slots")
    slots: list[SlotSpec] = []
    if isinstance(slots_raw, Mapping):
        slots_raw = [
            {"name": k, **(v if isinstance(v, Mapping) else {})}
            for k, v in slots_raw.items()
        ]
    for slot in slots_raw if isinstance(slots_raw, list) else ():
        if isinstance(slot, str):
            slots.append(SlotSpec(slot))
        elif isinstance(slot, Mapping) and isinstance(slot.get("name"), str):
            accepts = slot.get("accepts")
            most = slot.get("max")
            slots.append(
                SlotSpec(
                    slot["name"],
                    most
                    if isinstance(most, int) and not isinstance(most, bool)
                    else None,
                    tuple(str(a) for a in accepts) if isinstance(accepts, list) else (),
                )
            )
    events_raw = item.get("events", item.get("actions"))
    events = tuple(str(e) for e in events_raw) if isinstance(events_raw, list) else ()
    return ComponentSpec(
        name.strip(),
        tuple(props),
        tuple(slots),
        events,
        str(item.get("description", ""))[:200],
    )


# ---------------------------------------------------------------- pointers


def _tokens(path: str) -> list[str]:
    if path in ("", "/"):
        return []
    if not path.startswith("/"):
        raise DeclarativeError(
            f"data path {path!r} must start with '/'", hint="e.g. '/orders/0/id'"
        )
    return [t.replace("~1", "/").replace("~0", "~") for t in path[1:].split("/")]


def pointer_get(data: Any, path: str) -> Any:
    """The value at a JSON pointer; raises ``KeyError`` when absent."""
    node = data
    for token in _tokens(path):
        if isinstance(node, Mapping) and token in node:
            node = node[token]
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            raise KeyError(path)
    return node


def pointer_set(data: dict, path: str, value: Any) -> dict:
    """Set ``path`` (creating objects on the way); ``''``/``'/'`` replaces all."""
    tokens = _tokens(path)
    if not tokens:
        if not isinstance(value, dict):
            raise DeclarativeError("the root of the data model must be an object")
        return value
    node: Any = data
    for token in tokens[:-1]:
        if isinstance(node, dict):
            node = node.setdefault(token, {})
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            raise DeclarativeError(f"cannot set {path!r}: {token!r} is not a container")
    last = tokens[-1]
    if isinstance(node, dict):
        node[last] = value
    elif isinstance(node, list) and last.isdigit() and int(last) < len(node):
        node[int(last)] = value
    else:
        raise DeclarativeError(f"cannot set {path!r}")
    return data


def is_binding(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path"}
        and isinstance(value["path"], str)
    )


# ---------------------------------------------------------------- normalize


def _canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical(surface: Mapping[str, Any]) -> str:
    return _canon(surface)


def normalize(raw: Any, catalog_id: str = "") -> dict[str, Any]:
    """The canonical flat surface for a canonical or nested authoring shape.
    Structure only; the rules are ``validate``'s."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise DeclarativeError(
                "the surface is not valid JSON", hint="send an object, not text"
            ) from None
    if not isinstance(raw, Mapping):
        raise DeclarativeError(
            "a surface is an object {root | components, data?, actions?}",
            hint="see the declarative guide in the system prompt",
        )
    unknown = sorted(set(raw) - {"root", "components", "data", "actions", "catalog"})
    if unknown:
        raise DeclarativeError(
            f"unknown surface fields {unknown}",
            hint="allowed: root (or components), data, actions",
        )
    data = raw.get("data", {})
    actions = raw.get("actions", {})
    if not isinstance(data, Mapping) or not isinstance(actions, Mapping):
        raise DeclarativeError("'data' and 'actions' must be objects")
    out: dict[str, Any] = {
        "catalog": catalog_id or str(raw.get("catalog", "")),
        "components": [],
        "data": copy.deepcopy(dict(data)),
        "actions": copy.deepcopy(dict(actions)),
    }
    if "components" in raw:
        comps = raw["components"]
        if not isinstance(comps, list):
            raise DeclarativeError("'components' must be a list")
        out["components"] = [_flat_node(c) for c in comps]
    elif "root" in raw:
        used: set[str] = set()
        _collect_ids(raw["root"], used, 0)
        counter = [0]
        _flatten(raw["root"], out["components"], used, counter, ROOT_ID, 0)
    else:
        raise DeclarativeError(
            "a surface needs 'root' (a component tree) or 'components'",
            hint='{"root": {"component": "Card", "props": {...}, "children": [...]}}',
        )
    return out


def _flat_node(node: Any) -> dict[str, Any]:
    if not isinstance(node, Mapping):
        raise DeclarativeError("every component must be an object")
    body = dict(node)
    slots = dict(body.get("slots") or {})
    if "children" in body:
        slots.setdefault(DEFAULT_SLOT, body.pop("children"))
    return {
        "id": body.get("id"),
        "component": body.get("component"),
        "props": copy.deepcopy(body.get("props") or {}),
        "slots": {k: list(v) if isinstance(v, list) else v for k, v in slots.items()},
        "actions": copy.deepcopy(body.get("actions") or {}),
        **{
            k: body[k]
            for k in body
            if k not in {"id", "component", "props", "slots", "actions"}
        },
    }


def _collect_ids(node: Any, used: set[str], depth: int) -> None:
    if depth > LIMITS.max_depth + 4 or not isinstance(node, Mapping):
        return
    if isinstance(node.get("id"), str):
        used.add(node["id"])
    for child in _child_nodes(node):
        _collect_ids(child, used, depth + 1)


def _child_nodes(node: Mapping[str, Any]) -> Iterable[Any]:
    kids = node.get("children")
    if isinstance(kids, list):
        yield from kids
    slots = node.get("slots")
    if isinstance(slots, Mapping):
        for items in slots.values():
            if isinstance(items, list):
                yield from items


def _flatten(
    node: Any,
    out: list[dict[str, Any]],
    used: set[str],
    counter: list[int],
    forced: Optional[str],
    depth: int,
) -> str:
    if depth > LIMITS.max_depth + 4:
        raise DeclarativeError(f"the tree is nested deeper than {LIMITS.max_depth}")
    if not isinstance(node, Mapping):
        raise DeclarativeError("every component must be an object (or an id string)")
    ident = node.get("id") if isinstance(node.get("id"), str) else forced
    if ident is None:
        while True:
            counter[0] += 1
            ident = f"n{counter[0]}"
            if ident not in used:
                break
        used.add(ident)
    flat = _flat_node({k: v for k, v in node.items() if k not in ("children", "slots")})
    flat["id"] = ident
    out.append(flat)
    slots: dict[str, list[str]] = {}
    groups: list[tuple[str, Any]] = []
    if "children" in node:
        groups.append((DEFAULT_SLOT, node["children"]))
    if isinstance(node.get("slots"), Mapping):
        groups += list(node["slots"].items())
    for name, kids in groups:
        if not isinstance(kids, list):
            raise DeclarativeError(f"slot {name!r} must be a list of components")
        slots[str(name)] = [
            _flatten(k, out, used, counter, None, depth + 1)
            if isinstance(k, Mapping)
            else str(k)
            for k in kids
        ]
    flat["slots"] = slots
    return str(ident)


# ---------------------------------------------------------------- validate

_HTML = re.compile(r"<\s*/?\s*[a-zA-Z!]")
_SCHEME = re.compile(r"(?:javascript|vbscript)\s*:|data\s*:(?!image/)", re.I)
_EXTERNAL = re.compile(r"(?:https?\s*:)?//[\w.-]+\.[a-z]{2,}", re.I)
_EVENT_ATTR = re.compile(r"\bon[a-z]+\s*=", re.I)


def _scan(value: Any, where: str, found: list[Violation], depth: int = 0) -> None:
    """No executable or external content anywhere in a value."""
    if depth > 6:
        found.append(Violation("surface_depth", f"{where}: value nested deeper than 6"))
        return
    if isinstance(value, str):
        if len(value) > LIMITS.max_string:
            found.append(
                Violation(
                    "surface_size",
                    f"{where}: text is {len(value)} chars; the limit is {LIMITS.max_string}",
                    "shorten it or move bulk data to the data model",
                )
            )
        for rule, pattern, message in (
            (
                "surface_html",
                _HTML,
                "markup is not allowed in a surface (plain text only)",
            ),
            ("surface_scheme", _SCHEME, "javascript:/data: urls are not allowed"),
            (
                "surface_external",
                _EXTERNAL,
                "external urls are not allowed in a surface",
            ),
            ("surface_handler", _EVENT_ATTR, "inline event handlers are not allowed"),
        ):
            if pattern.search(value):
                found.append(Violation(rule, f"{where}: {message}", "use plain text"))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str) or key.startswith(("$", "__")):
                found.append(
                    Violation("surface_key", f"{where}: key {key!r} is not allowed")
                )
                continue
            _scan(item, f"{where}.{key}", found, depth + 1)
    elif isinstance(value, list):
        if len(value) > LIMITS.max_array:
            found.append(
                Violation(
                    "surface_size",
                    f"{where}: list of {len(value)}; limit {LIMITS.max_array}",
                )
            )
        for index, item in enumerate(value):
            _scan(item, f"{where}[{index}]", found, depth + 1)
    elif value is not None and not isinstance(value, (int, float, bool)):
        found.append(
            Violation("surface_type", f"{where}: value of type {type(value).__name__}")
        )


def _type_ok(prop: PropSpec, value: Any) -> Optional[str]:
    if is_binding(value):
        return None
    kind = prop.type
    if kind == "any":
        return None
    if kind == "string" and not isinstance(value, str):
        return "a string"
    if kind == "boolean" and not isinstance(value, bool):
        return "true or false"
    if kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "a number"
        if kind == "integer" and isinstance(value, float) and not value.is_integer():
            return "an integer"
    if kind == "array" and not isinstance(value, list):
        return "a list"
    if kind == "object" and not isinstance(value, Mapping):
        return "an object"
    return None


def validate(
    surface: Mapping[str, Any],
    catalog: Catalog,
    *,
    tools: Optional[Iterable[str]] = None,
    limits: Limits = LIMITS,
) -> list[Violation]:
    """Every violation of a canonical surface against ``catalog`` (all at once)."""
    found: list[Violation] = []
    text = canonical(surface)
    if len(text) > limits.max_chars:
        found.append(
            Violation(
                "surface_size",
                f"the surface is {len(text)} chars; the limit is {limits.max_chars}",
                "show fewer items, or bind larger data via the data model",
            )
        )
    comps = surface.get("components") or []
    if not comps:
        return found + [Violation("surface_root", "the surface has no components")]
    if len(comps) > limits.max_nodes:
        found.append(
            Violation(
                "surface_size",
                f"{len(comps)} components; the limit is {limits.max_nodes}",
                "simplify the surface",
            )
        )
    by_id: dict[str, Mapping[str, Any]] = {}
    for node in comps:
        ident = node.get("id")
        if not isinstance(ident, str) or not ID_PATTERN.match(ident):
            found.append(
                Violation(
                    "surface_id",
                    f"component id {ident!r} is not valid",
                    "letters, digits, '_' and '-', starting with a letter",
                )
            )
        elif ident in by_id:
            found.append(Violation("surface_id", f"duplicate component id {ident!r}"))
        else:
            by_id[ident] = node
    if ROOT_ID not in by_id:
        found.append(
            Violation(
                "surface_root",
                "no component has id 'root'",
                "the top component is the root",
            )
        )
    data = surface.get("data") or {}
    data_text = _canon(data)
    if len(data_text) > limits.max_data_chars:
        found.append(
            Violation(
                "surface_size",
                f"the data model is {len(data_text)} chars; the limit is {limits.max_data_chars}",
                "bind fewer rows",
            )
        )
    _scan(data, "data", found)
    actions = surface.get("actions") or {}
    names = _validate_actions(actions, tools, limits, found)
    parents: dict[str, str] = {}
    for ident, node in by_id.items():
        _validate_node(ident, node, by_id, catalog, data, names, parents, found)
    if ROOT_ID in by_id:
        _validate_tree(by_id, parents, limits, found)
    return found


def _validate_actions(
    actions: Any, tools: Optional[Iterable[str]], limits: Limits, found: list[Violation]
) -> set[str]:
    if not isinstance(actions, Mapping):
        found.append(Violation("surface_action", "'actions' must be an object"))
        return set()
    if len(actions) > limits.max_actions:
        found.append(
            Violation(
                "surface_size", f"{len(actions)} actions; limit {limits.max_actions}"
            )
        )
    known = set(tools) if tools is not None else None
    names: set[str] = set()
    for name, body in actions.items():
        where = f"action {name!r}"
        if not isinstance(name, str) or not ACTION_NAME.match(name):
            found.append(
                Violation(
                    "surface_action",
                    f"{where}: bad name",
                    "lowercase letters, digits, '_'",
                )
            )
            continue
        names.add(name)
        if not isinstance(body, Mapping) or body.get("kind") not in ACTION_KINDS:
            found.append(
                Violation(
                    "surface_action",
                    f"{where}: kind must be one of {list(ACTION_KINDS)}",
                    'message: {"kind":"message","text":"..."}; '
                    'tool: {"kind":"tool","tool":"<name>","args":{...}}',
                )
            )
            continue
        allowed = (
            {"kind", "text"} if body["kind"] == "message" else {"kind", "tool", "args"}
        )
        extra = sorted(set(body) - allowed)
        if extra:
            found.append(
                Violation(
                    "surface_action",
                    f"{where}: fields {extra} are not allowed",
                    f"allowed for {body['kind']}: {sorted(allowed)}",
                )
            )
        if body["kind"] == "message":
            text = body.get("text")
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text) > limits.max_action_text
            ):
                found.append(
                    Violation(
                        "surface_action",
                        f"{where}: text must be 1-{limits.max_action_text} chars",
                        "the text becomes the user's next message; {key} fills from context",
                    )
                )
            else:
                _scan(text, where, found)
        else:
            tool = body.get("tool")
            if not isinstance(tool, str) or not tool or tool in FORBIDDEN_TOOLS:
                found.append(
                    Violation(
                        "surface_action",
                        f"{where}: tool {tool!r} cannot be an action target",
                        "name one of your created read-only tools",
                    )
                )
            elif known is not None and tool not in known:
                found.append(
                    Violation(
                        "surface_action",
                        f"{where}: no tool named {tool!r}",
                        f"your tools: {sorted(known) or 'none'}",
                    )
                )
            args = body.get("args", {})
            if not isinstance(args, Mapping):
                found.append(
                    Violation("surface_action", f"{where}: args must be an object")
                )
            else:
                _scan(args, f"{where}.args", found)
    return names


def _validate_node(
    ident: str,
    node: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
    catalog: Catalog,
    data: Any,
    action_names: set[str],
    parents: dict[str, str],
    found: list[Violation],
) -> None:
    where = f"component {ident!r}"
    stray = sorted(set(node) - NODE_FIELDS)
    if stray:
        found.append(
            Violation(
                "unknown_field",
                f"{where}: fields {stray} are not allowed on a component",
                f"a component has {sorted(NODE_FIELDS)}",
            )
        )
    name = node.get("component")
    spec = catalog.get(name) if isinstance(name, str) else None
    if spec is None:
        found.append(
            Violation(
                "unknown_component",
                f"{where}: {name!r} is not in the catalog",
                f"use only: {list(catalog.names)}",
            )
        )
        return
    props = node.get("props") or {}
    if not isinstance(props, Mapping):
        found.append(Violation("surface_prop", f"{where}: props must be an object"))
        props = {}
    for key, value in props.items():
        prop = spec.prop(key)
        if prop is None:
            found.append(
                Violation(
                    "unknown_prop",
                    f"{where} ({spec.name}): prop {key!r} is not in the catalog",
                    f"{spec.name} props: {[p.name for p in spec.props] or 'none'}",
                )
            )
            continue
        _validate_value(where, prop, value, data, found)
    for prop in spec.props:
        if prop.required and prop.name not in props:
            found.append(
                Violation(
                    "missing_prop",
                    f"{where} ({spec.name}): required prop {prop.name!r} is missing",
                    f"add it ({_prop_text(prop)})",
                )
            )
    slots = node.get("slots") or {}
    if not isinstance(slots, Mapping):
        found.append(Violation("surface_slot", f"{where}: slots must be an object"))
        slots = {}
    for slot_name, kids in slots.items():
        slot = spec.slot(slot_name)
        if slot is None:
            found.append(
                Violation(
                    "unknown_slot",
                    f"{where} ({spec.name}): slot {slot_name!r} is not in the catalog",
                    f"{spec.name} slots: {[s.name for s in spec.slots] or 'none (it takes no children)'}",
                )
            )
            continue
        if not isinstance(kids, list) or not all(isinstance(k, str) for k in kids):
            found.append(
                Violation("surface_slot", f"{where}: slot {slot_name!r} must list ids")
            )
            continue
        if slot.max is not None and len(kids) > slot.max:
            found.append(
                Violation(
                    "surface_slot",
                    f"{where}: slot {slot_name!r} holds at most {slot.max} (got {len(kids)})",
                )
            )
        for kid in kids:
            child = by_id.get(kid)
            if child is None:
                found.append(
                    Violation(
                        "surface_ref",
                        f"{where}: slot {slot_name!r} points at missing id {kid!r}",
                    )
                )
                continue
            if kid in parents:
                found.append(
                    Violation(
                        "surface_ref",
                        f"component {kid!r} is placed twice ({parents[kid]!r} and {ident!r})",
                    )
                )
            parents[kid] = ident
            if slot.accepts and child.get("component") not in slot.accepts:
                found.append(
                    Violation(
                        "surface_slot",
                        f"{where}: slot {slot_name!r} accepts only {list(slot.accepts)}, not {child.get('component')!r}",
                    )
                )
    events = node.get("actions") or {}
    if not isinstance(events, Mapping):
        found.append(Violation("surface_action", f"{where}: actions must be an object"))
        return
    for event, body in events.items():
        if event not in spec.events:
            found.append(
                Violation(
                    "unknown_event",
                    f"{where} ({spec.name}): {event!r} is not an event of this component",
                    f"{spec.name} events: {list(spec.events) or 'none'}",
                )
            )
            continue
        if not isinstance(body, Mapping) or set(body) - {"action", "context"}:
            found.append(
                Violation(
                    "surface_action",
                    f"{where}: {event} must be {{action: <name>, context?: {{k: value|{{path}}}}}}",
                )
            )
            continue
        if body.get("action") not in action_names:
            found.append(
                Violation(
                    "unknown_action",
                    f"{where}: {event} names action {body.get('action')!r} which the surface does not declare",
                    f"declared actions: {sorted(action_names) or 'none'}",
                )
            )
        context = body.get("context", {})
        if not isinstance(context, Mapping):
            found.append(
                Violation("surface_action", f"{where}: context must be an object")
            )
            continue
        for key, value in context.items():
            if is_binding(value):
                _check_path(where, value["path"], data, found)
            else:
                _scan(value, f"{where}.context.{key}", found)


def _check_path(where: str, path: str, data: Any, found: list[Violation]) -> None:
    try:
        pointer_get(data, path)
    except (KeyError, DeclarativeError):
        found.append(
            Violation(
                "binding_path",
                f"{where}: binding {path!r} does not exist in the data model",
                "put the value in 'data' first (set_data / bind_result), then bind to its path",
            )
        )


def _validate_value(
    where: str, prop: PropSpec, value: Any, data: Any, found: list[Violation]
) -> None:
    label = f"{where}: prop {prop.name!r}"
    if is_binding(value):
        _check_path(label, value["path"], data, found)
        return
    problem = _type_ok(prop, value)
    if problem:
        found.append(
            Violation("prop_type", f"{label} must be {problem}", _prop_text(prop))
        )
        return
    if prop.enum and value not in prop.enum:
        found.append(
            Violation(
                "prop_enum",
                f"{label}={value!r} is not allowed",
                f"one of {list(prop.enum)}",
            )
        )
    if (
        prop.max_length is not None
        and isinstance(value, str)
        and len(value) > prop.max_length
    ):
        found.append(
            Violation("prop_length", f"{label} is longer than {prop.max_length}")
        )
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if prop.minimum is not None and value < prop.minimum:
            found.append(Violation("prop_range", f"{label} is below {prop.minimum}"))
        if prop.maximum is not None and value > prop.maximum:
            found.append(Violation("prop_range", f"{label} is above {prop.maximum}"))
    _scan(value, label, found)


def _validate_tree(
    by_id: Mapping[str, Mapping[str, Any]],
    parents: Mapping[str, str],
    limits: Limits,
    found: list[Violation],
) -> None:
    if ROOT_ID in parents:
        found.append(
            Violation("surface_ref", "the root cannot be a child of another component")
        )
    reachable: set[str] = set()
    stack = [(ROOT_ID, 1)]
    deepest = 1
    while stack:
        ident, depth = stack.pop()
        if ident in reachable:
            continue
        reachable.add(ident)
        deepest = max(deepest, depth)
        for kids in (by_id[ident].get("slots") or {}).values():
            if isinstance(kids, list):
                stack += [
                    (k, depth + 1) for k in kids if isinstance(k, str) and k in by_id
                ]
    if deepest > limits.max_depth:
        found.append(
            Violation(
                "surface_depth",
                f"nesting is {deepest} deep; the limit is {limits.max_depth}",
                "flatten it",
            )
        )
    orphans = sorted(set(by_id) - reachable)
    if orphans:
        found.append(
            Violation(
                "surface_orphan",
                f"components not reachable from the root: {orphans[:8]}",
                "place them in a slot or remove them",
            )
        )


# ---------------------------------------------------------------- patches

MAX_OPS = 30
OPS = (
    "set_props",
    "add",
    "remove",
    "replace",
    "set_data",
    "bind_result",
    "set_actions",
)


def apply_ops(
    surface: Mapping[str, Any],
    ops: Any,
    *,
    result_for: Optional[Any] = None,
) -> dict[str, Any]:
    """A new surface with ``ops`` applied in order (the input is not touched).

    ``result_for(tool) -> Any`` gives the latest result of a created tool for
    ``bind_result`` (None when there is none)."""
    if not isinstance(ops, Sequence) or isinstance(ops, (str, bytes)) or not ops:
        raise DeclarativeError(
            "patches must be a non-empty list of operations",
            hint='e.g. [{"op":"set_props","id":"total","props":{"value":43}}]; ops: '
            + ", ".join(OPS),
        )
    if len(ops) > MAX_OPS:
        raise DeclarativeError(
            f"at most {MAX_OPS} operations", hint="send the full surface instead"
        )
    out = copy.deepcopy(dict(surface))
    comps: list[dict[str, Any]] = out["components"]
    for number, op in enumerate(ops, 1):
        try:
            _apply(out, comps, op, result_for)
        except DeclarativeError as error:
            raise DeclarativeError(
                f"operation {number}: {error.message}", hint=error.hint
            ) from None
    out["components"] = comps
    return out


def _find(comps: list[dict[str, Any]], ident: Any) -> dict[str, Any]:
    for node in comps:
        if node.get("id") == ident:
            return node
    raise DeclarativeError(
        f"no component with id {ident!r}",
        hint=f"ids: {[c.get('id') for c in comps][:30]}",
    )


def _subtree(comps: list[dict[str, Any]], ident: str) -> set[str]:
    ids, stack = set(), [ident]
    while stack:
        current = stack.pop()
        if current in ids:
            continue
        ids.add(current)
        try:
            node = _find(comps, current)
        except DeclarativeError:
            continue
        for kids in (node.get("slots") or {}).values():
            if isinstance(kids, list):
                stack += [k for k in kids if isinstance(k, str)]
    return ids


def _apply(
    surface: dict[str, Any],
    comps: list[dict[str, Any]],
    op: Any,
    result_for: Optional[Any],
) -> None:
    if not isinstance(op, Mapping) or op.get("op") not in OPS:
        raise DeclarativeError(f"op must be one of {list(OPS)}")
    kind = op["op"]
    if kind == "set_props":
        node = _find(comps, op.get("id"))
        props = op.get("props")
        if not isinstance(props, Mapping) or not props:
            raise DeclarativeError(
                "set_props needs props: {name: value (null removes)}"
            )
        merged = dict(node.get("props") or {})
        for key, value in props.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        node["props"] = merged
    elif kind in ("add", "replace"):
        node_raw = op.get("node")
        if not isinstance(node_raw, Mapping):
            raise DeclarativeError(f"{kind} needs node: a nested component")
        used = {c.get("id") for c in comps if isinstance(c.get("id"), str)}
        used = {u for u in used if u}
        if kind == "replace":
            target = _find(comps, op.get("id"))
            old = _subtree(comps, target["id"])
            used -= old
            keep = target["id"]
        counter = [0]
        _collect_ids(node_raw, used, 0)
        fresh: list[dict[str, Any]] = []
        new_root = _flatten(
            node_raw, fresh, used, counter, keep if kind == "replace" else None, 0
        )
        if kind == "add":
            parent = _find(comps, op.get("parent"))
            slot = op.get("slot", DEFAULT_SLOT)
            kids = list((parent.get("slots") or {}).get(slot, []))
            index = op.get("index", len(kids))
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index <= len(kids)
            ):
                raise DeclarativeError(f"index must be 0..{len(kids)}")
            kids.insert(index, new_root)
            parent["slots"] = {**(parent.get("slots") or {}), slot: kids}
        else:
            comps[:] = [c for c in comps if c.get("id") not in old]
        comps.extend(fresh)
        clash = [
            c["id"]
            for c in fresh
            if sum(1 for d in comps if d.get("id") == c["id"]) > 1
        ]
        if clash:
            raise DeclarativeError(
                f"ids already in use: {clash}", hint="omit 'id' or choose new ones"
            )
    elif kind == "remove":
        ident = op.get("id")
        if ident == ROOT_ID:
            raise DeclarativeError(
                "the root cannot be removed", hint="replace it instead"
            )
        _find(comps, ident)
        gone = _subtree(comps, ident)
        comps[:] = [c for c in comps if c.get("id") not in gone]
        for node in comps:
            slots = node.get("slots") or {}
            node["slots"] = {
                k: [i for i in v if i not in gone] if isinstance(v, list) else v
                for k, v in slots.items()
            }
    elif kind == "set_data":
        path = op.get("path")
        if not isinstance(path, str) or "value" not in op:
            raise DeclarativeError("set_data needs path and value")
        surface["data"] = pointer_set(
            surface.setdefault("data", {}), path, copy.deepcopy(op["value"])
        )
    elif kind == "bind_result":
        path, tool = op.get("path"), op.get("tool")
        if not isinstance(path, str) or not isinstance(tool, str):
            raise DeclarativeError(
                "bind_result needs path and tool (and optional pointer)"
            )
        value = result_for(tool) if result_for else None
        if value is None:
            raise DeclarativeError(
                f"no result of tool {tool!r} in this conversation yet",
                hint="call the tool first; its latest result is what is bound",
            )
        pointer = op.get("pointer", "")
        try:
            value = pointer_get(value, pointer) if pointer else value
        except KeyError:
            raise DeclarativeError(f"the result has nothing at {pointer!r}") from None
        surface["data"] = pointer_set(
            surface.setdefault("data", {}), path, copy.deepcopy(value)
        )
    else:  # set_actions
        table = op.get("actions")
        if not isinstance(table, Mapping) or not table:
            raise DeclarativeError(
                "set_actions needs actions: {name: definition (null removes)}"
            )
        merged = dict(surface.get("actions") or {})
        for key, value in table.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
        surface["actions"] = merged


# ---------------------------------------------------------------- actions


@dataclasses.dataclass(frozen=True)
class ResolvedAction:
    kind: str
    #: ``message``: the text of the user message
    text: str = ""
    #: ``tool``: the tool and its arguments
    tool: str = ""
    args: Mapping[str, Any] = dataclasses.field(default_factory=dict)


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][\w-]*)\}")


def resolve_action(
    surface: Mapping[str, Any],
    action: str,
    context: Mapping[str, Any],
    *,
    max_text: int = LIMITS.max_action_text,
) -> ResolvedAction:
    """What a named action of ``surface`` does with the client's ``context``
    values. Structure only: the host decides whether a tool target may run."""
    body = (surface.get("actions") or {}).get(action)
    if not isinstance(body, Mapping):
        raise DeclarativeError(
            f"the surface declares no action {action!r}",
            hint=f"declared: {sorted(surface.get('actions') or {})}",
        )
    scalars = {
        k: v
        for k, v in context.items()
        if isinstance(k, str) and isinstance(v, (str, int, float, bool))
    }
    if body.get("kind") == "message":
        text = _PLACEHOLDER.sub(
            lambda m: str(scalars.get(m.group(1), "")), str(body.get("text", ""))
        ).strip()
        if not text:
            raise DeclarativeError("the action produced an empty message")
        return ResolvedAction("message", text=text[:max_text])
    args: dict[str, Any] = {}
    for key, value in (body.get("args") or {}).items():
        if isinstance(value, str) and (m := _PLACEHOLDER.fullmatch(value)):
            args[key] = scalars.get(m.group(1))
        else:
            args[key] = value
    return ResolvedAction("tool", tool=str(body.get("tool", "")), args=args)


def referenced_tools(surface: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                str(b["tool"])
                for b in (surface.get("actions") or {}).values()
                if isinstance(b, Mapping) and b.get("kind") == "tool"
            }
        )
    )


__all__ = [
    "ACTION_KINDS",
    "Catalog",
    "ComponentSpec",
    "DeclarativeError",
    "LIMITS",
    "Limits",
    "PropSpec",
    "ResolvedAction",
    "ROOT_ID",
    "SlotSpec",
    "apply_ops",
    "canonical",
    "is_binding",
    "normalize",
    "pointer_get",
    "pointer_set",
    "referenced_tools",
    "resolve_action",
    "validate",
]
