"""Registry-scale configuration. Everything that changes behaviour is off by
default: ``AdaptiveServices.registry`` is ``None`` until a deployment passes a
``RegistryConfig`` (a client pack builds it with ``from_mapping``; this module
reads no environment)."""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.registry.domain.govern import POLICIES
from control_plane.agent.adaptive.registry.domain.metrics import Sla, Staleness


@dataclasses.dataclass(frozen=True)
class RegistryConfig:
    # --- on-demand exposure (R1) ---
    #: bind only a small working set natively and find the rest by intent
    on_demand: bool = False
    #: a catalog with fewer exposed tools than this is bound whole (measured:
    #: bound whole is cheaper at 100 tools, on-demand 3x cheaper at 1,000; a small
    #: catalog is cheapest and most accurate bound natively)
    bind_all_below: int = 150
    working_set_max: int = 12
    #: tool names always bound
    pinned: tuple[str, ...] = ()
    #: the most recently used tools (from the usage traces) seeded into a turn
    recent_k: int = 4
    #: how many matches a search returns
    retrieve_k: int = 5
    #: most rows a listing returns
    list_cap: int = 20
    # --- response projection (R3) ---
    #: tools accept ``return_fields`` and the harness trims JSON results
    projection: bool = False
    #: oversize results are kept and readable with ``tool(op='read', artifact=...)``
    readable_artifacts: bool = True
    # --- governance (R4) ---
    #: off | non_interactive | all (see ``domain.govern``)
    enable_policy: str = "off"
    #: expose the read-only ``registry`` op (metrics, usage, pending, stale, feedback)
    registry_op: bool = False
    slas: Optional[Mapping[str, Sla]] = None
    staleness: Staleness = Staleness()
    #: most stale entries one archive pass may move
    archive_max_per_pass: int = 20
    #: most declared-check evals one pass may run
    eval_max_per_pass: int = 50

    def __post_init__(self) -> None:
        if self.enable_policy not in POLICIES:
            raise ValueError(f"enable_policy is one of {POLICIES}")
        if self.working_set_max < 1 or self.retrieve_k < 1 or self.list_cap < 1:
            raise ValueError("working_set_max, retrieve_k and list_cap are >= 1")

    @property
    def governs(self) -> bool:
        return self.enable_policy != "off"

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> RegistryConfig:
        data = dict(data or {})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown registry settings: {unknown}")
        if "pinned" in data:
            data["pinned"] = tuple(data["pinned"])
        if "slas" in data and data["slas"] is not None:
            data["slas"] = {k: Sla(**v) for k, v in data["slas"].items()}
        if "staleness" in data:
            data["staleness"] = Staleness(**data["staleness"])
        return cls(**data)


__all__ = ["RegistryConfig"]
