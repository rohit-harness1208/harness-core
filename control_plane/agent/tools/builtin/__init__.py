"""Core's builtin tools: generic tools any client may enable.

A builtin holds no client data and names no client. A client turns builtins on
by name in its ``config.yaml`` (``builtin_tools``); the agent kernel checks the
names at startup (an unknown one raises ``UnknownPlugin``) and builds them.
A session binds the enabled builtins plus its client's ``ToolProvider`` tools.

A pack decides where a builtin sits in its tool lists (and so which tiers or
personas get it) by naming it with a ``BuiltinRef``; an enabled builtin the
pack never places goes before the pack's tools in every session.

Registered by import path, so a builtin's dependencies load only when it is
enabled.
"""

from __future__ import annotations

import dataclasses
from importlib import import_module
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.domain.errors import UnknownPlugin

BUILTIN_TOOL = "builtin tool"

# name -> "module:class"
BUILTIN_TOOLS: dict[str, str] = {
    "python_executor": (
        "control_plane.agent.tools.builtin.python_executor:PythonExecutor"
    ),
    "render_chart": "control_plane.agent.tools.builtin.render_chart:RenderChart",
    "render_table": "control_plane.agent.tools.builtin.render_table:RenderTable",
    "load_skill": "control_plane.agent.tools.builtin.load_skill:LoadSkill",
    "ask_agent": "control_plane.agent.tools.builtin.ask_agent:AskAgent",
}

# name -> "module:attribute" of the builtin's ToolSpec (importable without
# building the tool, e.g. for a pack's voice declarations).
BUILTIN_SPECS: dict[str, str] = {
    "python_executor": "control_plane.agent.tools.builtin.python_executor:SPEC",
    "render_chart": "control_plane.agent.tools.builtin.specs.render_chart:SPEC",
    "render_table": "control_plane.agent.tools.builtin.specs.render_table:SPEC",
    "load_skill": "control_plane.agent.tools.builtin.load_skill:SPEC",
    "ask_agent": "control_plane.agent.tools.builtin.ask_agent:SPEC",
}


@dataclasses.dataclass(frozen=True)
class BuiltinRef:
    """A pack's placeholder for a builtin in its tool lists (by name).

    Core puts the builtin there when the client enables it, and drops the
    placeholder when it does not.
    """

    name: str


def _import(target: str) -> Any:
    module, _, attribute = target.partition(":")
    return getattr(import_module(module), attribute)


def check_builtin_names(
    names: Sequence[str], registry: Optional[Mapping[str, str]] = None
) -> tuple[str, ...]:
    """``names`` as a tuple; raises ``UnknownPlugin`` for a name not registered."""
    known = sorted(registry or BUILTIN_TOOLS)
    for name in names:
        if not name or name not in known:
            raise UnknownPlugin(BUILTIN_TOOL, name, known)
    return tuple(names)


def builtin_tool_class(name: str, registry: Optional[Mapping[str, str]] = None):
    """The builtin's class, imported."""
    registry = registry or BUILTIN_TOOLS
    check_builtin_names([name], registry)
    return _import(registry[name])


def builtin_tool_spec(name: str) -> Any:
    """The builtin's ``ToolSpec`` (what the model is told on chat and voice)."""
    check_builtin_names([name], BUILTIN_SPECS)
    return _import(BUILTIN_SPECS[name])


__all__ = [
    "BUILTIN_SPECS",
    "BUILTIN_TOOL",
    "BUILTIN_TOOLS",
    "BuiltinRef",
    "builtin_tool_class",
    "builtin_tool_spec",
    "check_builtin_names",
]
