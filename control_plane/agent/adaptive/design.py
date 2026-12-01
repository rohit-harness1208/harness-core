"""The frontend's design system, as the turn supplies it (tokens + components).

It arrives in the session metadata (``design_system``: ``{"tokens": {name:
value}, "components": [...]}``). The system prompt tells the agent to build UI
only from these tokens; the output check refuses a card that uses another.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.declarative import Catalog

#: the ways a client may let the agent show UI
UI_MODES = ("declarative", "html", "react", "mcp_app")
DEFAULT_UI_MODES = ("declarative", "html")

#: The design system comes from the frontend's session metadata and is pasted
#: into the system prompt: every field is bounded and single-line so a hostile
#: payload can neither flood the context nor fake a prompt section or a rule.
MAX_TOKENS = 200
MAX_COMPONENTS = 60
MAX_PROPS = 20
MAX_RULES = 20
MAX_VALUE_CHARS = 120
MAX_RULE_CHARS = 300
MAX_NAME_CHARS = 80
_IDENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}")
_CONTROL = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u200b-\u200f\u202a-\u202e\u2066-\u2069]+"
)


def _line(value: Any, limit: int) -> str:
    """One bounded line of plain text (control, bidi and line-break characters
    become spaces)."""
    return _CONTROL.sub(" ", str(value)).strip()[:limit]


@dataclasses.dataclass(frozen=True)
class DesignSystem:
    #: token name (without ``--``) -> value
    tokens: tuple[tuple[str, str], ...] = ()
    #: component names (``component_props`` has each one's props)
    components: tuple[str, ...] = ()
    name: str = ""
    #: free-text design rules shown to the agent
    rules: tuple[str, ...] = ()
    #: (component name, its prop names)
    component_props: tuple[tuple[str, tuple[str, ...]], ...] = ()
    #: the trusted component catalog for declarative surfaces (None: none)
    catalog: Optional[Catalog] = None
    #: modes the client allows (None: not stated, the deployment default)
    ui_modes: Optional[tuple[str, ...]] = None

    @property
    def token_names(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.tokens)

    @property
    def empty(self) -> bool:
        return not self.tokens

    @property
    def has_catalog(self) -> bool:
        return self.catalog is not None and not self.catalog.empty

    @classmethod
    def from_metadata(cls, metadata: Any) -> DesignSystem:
        """Parse ``session_metadata`` (anything malformed gives the empty system)."""
        raw = metadata.get("design_system") if isinstance(metadata, Mapping) else None
        if not isinstance(raw, Mapping):
            return cls()
        tokens = raw.get("tokens")
        pairs: list[tuple[str, str]] = []
        if isinstance(tokens, Mapping):
            for name, value in list(tokens.items())[:MAX_TOKENS]:
                clean = name.strip().lstrip("-") if isinstance(name, str) else ""
                if _IDENT.fullmatch(clean):
                    pairs.append((clean, _line(value, MAX_VALUE_CHARS)))
        names: list[str] = []
        specs: list[tuple[str, tuple[str, ...]]] = []
        components = raw.get("components")
        for item in components[:MAX_COMPONENTS] if isinstance(components, list) else ():
            if isinstance(item, Mapping):
                label, props = item.get("name"), item.get("props")
            else:
                label, props = str(item), None
            if not isinstance(label, str) or not _IDENT.fullmatch(label.strip()):
                continue
            label = label.strip()
            if isinstance(props, Mapping):
                props = list(props)
            prop_names = (
                tuple(
                    p
                    for p in (str(p).strip() for p in props[:MAX_PROPS])
                    if _IDENT.fullmatch(p)
                )
                if isinstance(props, (list, tuple))
                else ()
            )
            names.append(label)
            specs.append((label, prop_names))
        catalog = Catalog.from_raw(raw.get("catalog"))
        if catalog is not None:  # a catalog also tells the react/html guide
            for spec in catalog.components:
                if spec.name not in names:
                    names.append(spec.name)
                    specs.append((spec.name, tuple(p.name for p in spec.props)))
        modes = raw.get("ui_modes")
        parsed_modes = (
            tuple(dict.fromkeys(m for m in modes if m in UI_MODES))
            if isinstance(modes, list)
            else None
        )
        rules = raw.get("rules")
        label = raw.get("name")
        return cls(
            tuple(sorted(pairs)),
            tuple(names),
            _line(label, MAX_NAME_CHARS) if isinstance(label, str) else "",
            tuple(r for r in (_line(r, MAX_RULE_CHARS) for r in rules[:MAX_RULES]) if r)
            if isinstance(rules, list)
            else (),
            tuple(specs),
            catalog,
            parsed_modes,
        )

    def describe(self) -> str:
        """The prompt block naming the tokens, components and rules."""
        title = f" ({self.name})" if self.name else ""
        lines = [f"Design system{title} (use only these for any UI you build):"]
        if not self.tokens:
            lines[0] = f"Design system{title}: no tokens were supplied."
        lines += [f"- var(--{name}) = {value}" for name, value in self.tokens]
        if self.component_props:
            lines.append(
                "Components: "
                + "; ".join(
                    f"{name}({', '.join(props)})" if props else name
                    for name, props in self.component_props
                )
            )
        elif self.components:
            lines.append("Components: " + ", ".join(self.components))
        if self.has_catalog:
            lines.append(self.catalog.describe())
        if self.rules:
            lines.append("Rules:")
            lines += [f"- {rule}" for rule in self.rules]
        return "\n".join(lines)


__all__ = ["DEFAULT_UI_MODES", "UI_MODES", "DesignSystem"]
