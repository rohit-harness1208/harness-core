"""Event bodies of registry governance. They share the scope's hash-chained log
with tool, skill and run events (one source for audit and replay) and register
their types with the log's vocabulary. The catalog fold ignores them.
"""

from __future__ import annotations

import dataclasses
from typing import ClassVar, Optional

from control_plane.agent.adaptive.domain.events import EventBody, register_event_type

KINDS = ("tool", "skill")
TIERS = ("platform", "core", "standard", "experimental")


@dataclasses.dataclass(frozen=True)
class RegistryMetaEvent(EventBody):
    """Who owns an entry and how critical it is (the latest event wins)."""

    TYPE: ClassVar[str] = "registry_meta"
    kind: str = "tool"
    name: str = ""
    owner: str = ""
    team: str = ""
    #: where it may be used: user | team | tenant
    scope: str = "user"
    tier: str = "experimental"
    by: str = ""


@dataclasses.dataclass(frozen=True)
class RegistryDecisionEvent(EventBody):
    """A person's decision on one exact content hash.

    ``enable``/``approve`` pin the hash (what may be exposed to the model);
    ``reject`` marks a hash never to serve; ``disable`` unpins; ``archive`` and
    ``restore`` record staleness housekeeping. ``diff`` is the model-visible
    change the decision was made on (what the approver saw).
    """

    TYPE: ClassVar[str] = "registry_decision"
    kind: str = "tool"
    name: str = ""
    hash: str = ""
    decision: str = ""
    by: str = ""
    reason: str = ""
    diff: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class RegistryEvalEvent(EventBody):
    """A continuous-eval run of an entry's declared checks."""

    TYPE: ClassVar[str] = "registry_eval"
    kind: str = "tool"
    name: str = ""
    hash: str = ""
    passed: int = 0
    total: int = 0
    duration_ms: int = 0
    failures: tuple = ()


@dataclasses.dataclass(frozen=True)
class RegistryExperimentEvent(EventBody):
    """An A/B of two versions of one entry: ``started``, then ``stopped`` or
    ``decided`` (the winner is computed in code from usage, never by a model)."""

    TYPE: ClassVar[str] = "registry_experiment"
    experiment: str = ""
    kind: str = "tool"
    name: str = ""
    a_hash: str = ""
    b_hash: str = ""
    #: share of runs served the B version, in 0..1
    split_b: float = 0.5
    state: str = "started"
    by: str = ""
    reason: str = ""
    guardrails: Optional[dict] = None
    winner: str = ""


for _body in (
    RegistryMetaEvent,
    RegistryDecisionEvent,
    RegistryEvalEvent,
    RegistryExperimentEvent,
):
    register_event_type(_body)

__all__ = [
    "KINDS",
    "RegistryDecisionEvent",
    "RegistryEvalEvent",
    "RegistryExperimentEvent",
    "RegistryMetaEvent",
    "TIERS",
]
