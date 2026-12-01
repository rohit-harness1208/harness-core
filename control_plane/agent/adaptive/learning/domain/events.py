"""Event bodies of learning and watching, and the skill catalog as a fold.

They share the scope's log with tool and run events (one source for audit,
replay and the learner) and register their types with the log's vocabulary.
Only ``skill_version``, ``skill_gate`` and ``skill_outcome`` change the skill
catalog; the rest are the audit record.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Iterable, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import (
    Envelope,
    EventBody,
    register_event_type,
)
from control_plane.agent.adaptive.learning.domain.skill import (
    SkillRecord,
    SkillState,
    SkillVersion,
)


@dataclasses.dataclass(frozen=True)
class SkillVersionEvent(EventBody):
    """A skill version was written (``state == "candidate"`` with ``content``)
    or moved to ``state``."""

    TYPE: ClassVar[str] = "skill_version"
    skill: str = ""
    version: int = 0
    hash: str = ""
    state: str = ""
    by: str = ""
    reason: str = ""
    content: Optional[dict] = None
    provenance: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class SkillGateEvent(EventBody):
    """The gate's evidence for one exact hash (promotion binds to it)."""

    TYPE: ClassVar[str] = "skill_gate"
    skill: str = ""
    version: int = 0
    hash: str = ""
    gate_id: str = ""
    verdict: str = ""  # pass | fail | needs_review
    evidence_class: str = ""  # A | B
    reasons: tuple = ()
    report: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class SkillLoadedEvent(EventBody):
    """A skill (or some of its sections) reached the model in a run."""

    TYPE: ClassVar[str] = "skill_loaded"
    skill: str = ""
    version: int = 0
    hash: str = ""
    sections: tuple = ()
    via: str = "read"  # read | prefetch


@dataclasses.dataclass(frozen=True)
class SkillOutcomeEvent(EventBody):
    """A run that had the skill in context finished well or badly."""

    TYPE: ClassVar[str] = "skill_outcome"
    skill: str = ""
    version: int = 0
    hash: str = ""
    run_id: str = ""
    helpful: bool = True
    #: paired counterfactual saving of this request (None: not measured)
    saving: Optional[float] = None


@dataclasses.dataclass(frozen=True)
class LearnerRunEvent(EventBody):
    """The learner looked at a run (idempotent marker + what it cost)."""

    TYPE: ClassVar[str] = "learner_run"
    run_id: str = ""
    outcome: str = ""  # proposed | nothing | skipped | failed
    skills: tuple = ()
    tokens_in: int = 0
    tokens_out: int = 0
    note: str = ""


@dataclasses.dataclass(frozen=True)
class WatchBaselineEvent(EventBody):
    """What a tool normally looks like, learned from observed behavior."""

    TYPE: ClassVar[str] = "watch_baseline"
    tool: str = ""
    hash: str = ""
    baseline: Optional[dict] = None


@dataclasses.dataclass(frozen=True)
class WatchSignalEvent(EventBody):
    """Signals the deterministic detector raised, and what the model made of them."""

    TYPE: ClassVar[str] = "watch_signal"
    tool: str = ""
    hash: str = ""
    signals: tuple = ()
    severity: str = ""
    action: str = ""
    rationale: str = ""


@dataclasses.dataclass(frozen=True)
class WatchDrillEvent(EventBody):
    """An injected-fault drill: which faults were caught, how fast."""

    TYPE: ClassVar[str] = "watch_drill"
    tool: str = ""
    hash: str = ""
    results: Optional[dict] = None
    passed: bool = False
    flagged: bool = False


@dataclasses.dataclass(frozen=True)
class StateCheckpointEvent(EventBody):
    """The tool catalog's fingerprint when a run ended (replay checks it)."""

    TYPE: ClassVar[str] = "state_checkpoint"
    digest: str = ""
    catalog_version: int = 0


for _cls in (
    StateCheckpointEvent,
    SkillVersionEvent,
    SkillGateEvent,
    SkillLoadedEvent,
    SkillOutcomeEvent,
    LearnerRunEvent,
    WatchBaselineEvent,
    WatchSignalEvent,
    WatchDrillEvent,
):
    register_event_type(_cls)

SKILL_EVENT_TYPES = frozenset(
    {SkillVersionEvent.TYPE, SkillGateEvent.TYPE, SkillOutcomeEvent.TYPE}
)


def apply_skill_event(
    records: dict[str, SkillRecord], event: EventBody, *, envelope_by: str = ""
) -> None:
    """Fold one skill event into ``records`` (the dict is mutated, records are
    immutable)."""
    if isinstance(event, SkillVersionEvent):
        record = records.get(event.skill) or SkillRecord(event.skill)
        if event.content is not None:
            version = SkillVersion.from_dict(event.content)
            if version.hash != event.hash or version.number != event.version:
                raise IntegrityError(
                    f"event for skill {event.skill!r} v{event.version} disagrees "
                    "with its content"
                )
            if event.state != SkillState.CANDIDATE:
                raise IntegrityError("a skill version is first recorded as a candidate")
            record = record.with_version(version, event.by, event.provenance or {})
        else:
            if record.entry(event.version).version.hash != event.hash:
                raise IntegrityError(
                    f"skill {event.skill!r} v{event.version}: hash does not match"
                )
            record = record.transition(
                event.version, SkillState(event.state), event.reason
            )
        records[event.skill] = record
    elif isinstance(event, SkillGateEvent):
        record = records.get(event.skill)
        if record is None or record.entry(event.version).version.hash != event.hash:
            raise IntegrityError(f"gate evidence for unknown skill {event.skill!r}")
        records[event.skill] = record.with_gate(
            event.version,
            {
                "gate_id": event.gate_id,
                "verdict": event.verdict,
                "evidence_class": event.evidence_class,
                "reasons": list(event.reasons),
                "report": event.report or {},
            },
        )
    elif isinstance(event, SkillOutcomeEvent):
        record = records.get(event.skill)
        if record is None or not 1 <= event.version <= len(record.entries):
            return  # an outcome for a skill we no longer know is harmless
        if record.entry(event.version).version.hash != event.hash:
            return
        records[event.skill] = record.with_outcome(
            event.version, event.helpful, event.saving
        )


def fold_skills(envelopes: Iterable[Envelope]) -> Mapping[str, SkillRecord]:
    records: dict[str, SkillRecord] = {}
    for envelope in envelopes:
        if envelope.type in SKILL_EVENT_TYPES:
            apply_skill_event(records, envelope.body)
    return records


__all__: list[Any] = [
    "LearnerRunEvent",
    "SKILL_EVENT_TYPES",
    "SkillGateEvent",
    "StateCheckpointEvent",
    "SkillLoadedEvent",
    "SkillOutcomeEvent",
    "SkillVersionEvent",
    "WatchBaselineEvent",
    "WatchDrillEvent",
    "WatchSignalEvent",
    "apply_skill_event",
    "fold_skills",
]
