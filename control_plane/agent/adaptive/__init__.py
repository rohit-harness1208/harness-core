"""A self-extending agent harness: the agent builds its own tools.

Public surface (re-exported by ``control_plane.sdk``): ``Capability``,
``Scope``, ``ToolStore`` (the socket a persistence adapter implements),
``DesignSystem`` and ``SeedCatalog``/``FileSeedCatalog`` (starter tools as data). Everything else is internal; see ``DESIGN.md``.
"""

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.capability import Capability
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import ToolStore
from control_plane.agent.adaptive.seeds import FileSeedCatalog, SeedCatalog

__all__ = [
    "Capability",
    "DesignSystem",
    "FileSeedCatalog",
    "Scope",
    "SeedCatalog",
    "ToolStore",
]
