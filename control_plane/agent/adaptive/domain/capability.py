"""What a tool may do.

A capability is a named permission a tool declares up front. Core never looks
at a tool's name: it looks at its capabilities (and its declared needs).
``INTERNAL`` capabilities touch nothing outside the harness; ``RISKY`` ones
reach out (network, secrets, writes) and need an approval bound to the
version's content hash.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Iterable

from control_plane.agent.adaptive.domain.errors import UnknownCapability


class Risk(StrEnum):
    INTERNAL = "internal"
    RISKY = "risky"


class OpClass(StrEnum):
    """What an operation does, whatever its name: policy keys on this."""

    READ = "read"
    DRAFT = "draft"
    WRITE = "write"


class Capability(StrEnum):
    #: Pure computation on the arguments (implied for every tool).
    COMPUTE = "compute"
    #: May return an ``html_card`` the frontend renders.
    UI_HTML = "ui.html"
    #: May return a React (TSX/JSX) ``ui_artifact`` the frontend compiles and
    #: renders in a sandboxed iframe against its design system.
    UI_REACT = "ui.react"
    #: May return a declarative ``ui_artifact``: a surface of components from
    #: the client's trusted catalog (nothing to execute).
    UI_DECLARATIVE = "ui.declarative"
    #: May return an ``mcp_app`` ``ui_artifact``: an HTML document served as an MCP
    #: Apps ``ui://`` resource into the client's sandboxed iframe (host-gated).
    UI_MCP_APP = "ui.mcp_app"
    #: Requests through the host-mediated JSON channel (the sandbox has no
    #: network of its own; the host picks the host, adds credentials, scrubs
    #: the reply). Phase 2, behind ``connectors.sandbox.DraftSandbox``.
    IO_MEDIATED = "io.mediated"
    #: Read a credential through the broker. Phase 2.
    SECRETS_READ = "secrets.read"
    #: Write to an external system. Phase 2.
    WRITE_EXTERNAL = "write.external"

    @property
    def risk(self) -> Risk:
        return RISK[self]


RISK = {
    Capability.COMPUTE: Risk.INTERNAL,
    Capability.UI_HTML: Risk.INTERNAL,
    Capability.UI_REACT: Risk.INTERNAL,
    Capability.UI_DECLARATIVE: Risk.INTERNAL,
    Capability.UI_MCP_APP: Risk.INTERNAL,
    Capability.IO_MEDIATED: Risk.RISKY,
    Capability.SECRETS_READ: Risk.RISKY,
    Capability.WRITE_EXTERNAL: Risk.RISKY,
}


def op_class_of(capabilities: Iterable[Capability]) -> OpClass:
    """A tool call's class: ``write`` with a write capability, else ``read``."""
    if Capability.WRITE_EXTERNAL in set(capabilities):
        return OpClass.WRITE
    return OpClass.READ


def known_capabilities() -> list[str]:
    return [capability.value for capability in Capability]


def parse_capabilities(names: Iterable[str]) -> tuple[Capability, ...]:
    """The capabilities named, sorted and de-duplicated; ``compute`` is always
    present. Raises ``UnknownCapability`` for a name that is not one."""
    parsed = {Capability.COMPUTE}
    for name in names:
        try:
            parsed.add(Capability(name))
        except ValueError:
            raise UnknownCapability(
                f"unknown capability {name!r}",
                hint=f"use only: {', '.join(known_capabilities())}",
                details={"capability": str(name)},
            ) from None
    return tuple(sorted(parsed, key=lambda c: c.value))


__all__ = [
    "Capability",
    "OpClass",
    "RISK",
    "Risk",
    "known_capabilities",
    "op_class_of",
    "parse_capabilities",
]
