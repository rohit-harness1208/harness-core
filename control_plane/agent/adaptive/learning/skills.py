"""The skill store: skills as events beside tools, plus platform skill files.

Skills live in the same per-scope, hash-chained log as tools (D1), so audit,
replay and the learner read one source. Three origins, one precedence:

    platform (SKILL.md files shipped with the deployment, read-only)
      < tenant (scope without a user; promoted by a person)
      < user (the scope of the user whose runs taught it)

A user's skill shadows the tenant's, which shadows the platform's. A learned
skill is written to the user's scope and can reach the tenant's only through a
person's promotion; nothing learned ever becomes platform (platform skills are
files in the deployment, no code path writes them).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import (
    InvalidRequest,
    NotPermitted,
    VersionNotFound,
)
from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.domain.events import (
    SkillGateEvent,
    SkillOutcomeEvent,
    SkillVersionEvent,
    apply_skill_event,
)
from control_plane.agent.adaptive.learning.domain.promotion import check_approver
from control_plane.agent.adaptive.learning.domain.skill import (
    MAX_DESCRIPTION,
    MAX_TAG,
    MAX_TAGS,
    MAX_WHEN,
    SkillRecord,
    SkillState,
    SkillVersion,
    clean_text,
    one_line,
    parse_skill_md,
)
from control_plane.agent.adaptive.ports import IdGen, ToolStore

PLATFORM = "platform"
TENANT = "tenant"
USER = "user"


@dataclasses.dataclass(frozen=True)
class VisibleSkill:
    """An active skill as one scope sees it."""

    version: SkillVersion
    origin: str
    helpful: int = 0
    harmful: int = 0

    @property
    def name(self) -> str:
        return self.version.name


class PlatformSkills:
    """Skills shipped as files: ``<dir>/<name>/SKILL.md``. Read-only; nothing
    in the harness writes them."""

    def __init__(self, versions: Sequence[SkillVersion] = ()) -> None:
        self.versions = {v.name: v for v in versions}

    @classmethod
    def from_directory(cls, directory: Optional[Path]) -> PlatformSkills:
        if directory is None or not Path(directory).is_dir():
            return cls()
        found: list[SkillVersion] = []
        for path in sorted(Path(directory).glob("*/SKILL.md")):
            doc = parse_skill_md(path.read_text(encoding="utf-8"))
            name = doc.name or path.parent.name
            found.append(
                SkillVersion(
                    name=name,
                    number=1,
                    description=doc.description,
                    when_to_use=doc.when_to_use,
                    tags=doc.tags,
                    body=doc.body,
                )
            )
        return cls(found)


class SkillStore:
    """Skill lifecycle over a ``ToolStore`` log. Reads are incremental (a
    folded cache per scope, advanced by ``read_log(after_seq)``)."""

    def __init__(
        self,
        store: ToolStore,
        ids: IdGen,
        platform: Optional[PlatformSkills] = None,
    ) -> None:
        self.store = store
        self.ids = ids
        self.platform = platform or PlatformSkills()
        self._cache: dict[str, tuple[int, dict[str, SkillRecord]]] = {}

    # ---------- reads ----------

    async def load(self, scope: Scope) -> Mapping[str, SkillRecord]:
        last, records = self._cache.get(scope.key, (0, {}))
        records = dict(records)
        fresh = await self.store.read_log(scope, after_seq=last)
        for envelope in fresh:
            apply_skill_event_if_any(records, envelope)
            last = envelope.seq
        self._cache[scope.key] = (last, records)
        return records

    async def visible(self, scope: Scope) -> dict[str, VisibleSkill]:
        """Active skills for ``scope`` after precedence (platform < tenant < user)."""
        merged: dict[str, VisibleSkill] = {
            name: VisibleSkill(version, PLATFORM)
            for name, version in self.platform.versions.items()
        }
        layers: list[tuple[str, Scope]] = [(TENANT, scope.tenant_scope())]
        if not scope.is_tenant:
            layers.append((USER, scope))
        for origin, layer_scope in layers:
            for name, record in (await self.load(layer_scope)).items():
                entry = record.active_entry
                if entry is None:
                    continue
                merged[name] = VisibleSkill(
                    entry.version,
                    origin,
                    entry.outcomes.helpful,
                    entry.outcomes.harmful,
                )
        return merged

    async def record(self, scope: Scope, name: str) -> Optional[SkillRecord]:
        return (await self.load(scope)).get(name)

    # ---------- writes ----------

    async def _append(
        self, scope: Scope, body: Any, actor: Actor, event_id: Optional[str] = None
    ) -> None:
        records = dict(await self.load(scope))
        apply_skill_event(records, body)  # an illegal move raises before storing
        await self.store.append(
            scope, [Event(event_id or self.ids.new_id(), body)], actor=actor
        )

    async def propose(
        self,
        scope: Scope,
        *,
        name: str,
        description: str,
        when_to_use: str,
        tags: Sequence[str],
        body: str,
        probes: Sequence[Mapping[str, Any]] = (),
        by: str,
        provenance: Optional[Mapping[str, Any]] = None,
        actor: Optional[Actor] = None,
    ) -> SkillVersion:
        """Stage a new version as a ``candidate`` (invisible to the agent).
        Identical content to the latest version is refused (a no-op)."""
        if scope.is_tenant:
            raise NotPermitted(
                "learned skills are staged in a user's scope",
                hint="a person promotes a skill to the tenant afterwards",
            )
        record = (await self.load(scope)).get(name) or SkillRecord(name)
        version = SkillVersion(
            name=name,
            number=record.next_number,
            description=one_line(description, MAX_DESCRIPTION),
            when_to_use=one_line(when_to_use, MAX_WHEN),
            tags=tuple(t for t in (one_line(t, MAX_TAG) for t in tags) if t)[:MAX_TAGS],
            body=clean_text(body).strip(),
            probes=tuple(dict(p) for p in probes),
        )
        if record.entries and record.entries[-1].version.hash == version.hash:
            raise InvalidRequest(
                f"skill {name!r} already has exactly this content",
                hint="nothing to propose",
            )
        await self._append(
            scope,
            SkillVersionEvent(
                skill=name,
                version=version.number,
                hash=version.hash,
                state=SkillState.CANDIDATE,
                by=by,
                content=version.to_dict(),
                provenance=dict(provenance or {}),
            ),
            actor or Actor("learner"),
            event_id=f"skillv:{name}:{version.number}:{version.hash[:16]}",
        )
        return version

    async def record_gate(
        self,
        scope: Scope,
        name: str,
        number: int,
        *,
        gate_id: str,
        verdict: str,
        evidence_class: str,
        reasons: Sequence[str],
        report: Mapping[str, Any],
        actor: Optional[Actor] = None,
    ) -> None:
        record = await self._record_or_raise(scope, name)
        entry = record.entry(number)
        await self._append(
            scope,
            SkillGateEvent(
                skill=name,
                version=number,
                hash=entry.version.hash,
                gate_id=gate_id,
                verdict=verdict,
                evidence_class=evidence_class,
                reasons=tuple(reasons),
                report=dict(report),
            ),
            actor or Actor("gate"),
        )

    async def _record_or_raise(self, scope: Scope, name: str) -> SkillRecord:
        record = await self.record(scope, name)
        if record is None:
            raise VersionNotFound(f"no skill named {name!r} in this scope")
        return record

    async def move(
        self,
        scope: Scope,
        name: str,
        number: int,
        to: SkillState,
        *,
        by: str,
        reason: str = "",
        actor: Optional[Actor] = None,
    ) -> None:
        """One lifecycle move. Activating while another version is active
        deprecates the old one first (atomically ordered: deprecate, activate)."""
        record = await self._record_or_raise(scope, name)
        entry = record.entry(number)
        actor = actor or Actor("learner")
        if to is SkillState.ACTIVE and record.active is not None:
            old = record.active
            await self._append(
                scope,
                SkillVersionEvent(
                    skill=name,
                    version=old.number,
                    hash=old.hash,
                    state=SkillState.DEPRECATED,
                    by=by,
                    reason=f"superseded by v{number}",
                ),
                actor,
            )
        await self._append(
            scope,
            SkillVersionEvent(
                skill=name,
                version=number,
                hash=entry.version.hash,
                state=to,
                by=by,
                reason=reason,
            ),
            actor,
        )

    async def approve(
        self,
        scope: Scope,
        name: str,
        number: int,
        *,
        approver: str,
        expected_hash: str,
        reason: str = "approved",
    ) -> None:
        """A person promotes a ``needs_review`` (or candidate) version. Bound to
        the exact hash the person saw; the agent, learner and gate never may,
        nor may the author."""
        record = await self._record_or_raise(scope, name)
        entry = record.entry(number)
        refusal = check_approver(approver, entry.by)
        if refusal:
            raise NotPermitted(refusal)
        if entry.version.hash != expected_hash:
            raise InvalidRequest(
                "the version changed since it was reviewed",
                hint="review the current content and approve its hash",
            )
        await self.move(
            scope,
            name,
            number,
            SkillState.ACTIVE,
            by=approver,
            reason=reason,
            actor=Actor(approver),
        )

    async def outcome(
        self,
        scope: Scope,
        name: str,
        version: SkillVersion,
        *,
        run_id: str,
        helpful: bool,
        saving: Optional[float] = None,
    ) -> None:
        """Count a run's outcome against the version that was in context
        (idempotent per run and skill)."""
        await self._append(
            scope,
            SkillOutcomeEvent(
                skill=name,
                version=version.number,
                hash=version.hash,
                run_id=run_id,
                helpful=helpful,
                saving=saving,
            ),
            Actor("learner", run_id),
            event_id=f"skillo:{run_id}:{name}:{version.number}",
        )


def apply_skill_event_if_any(records: dict[str, SkillRecord], envelope: Any) -> None:
    from control_plane.agent.adaptive.learning.domain.events import SKILL_EVENT_TYPES

    if envelope.type in SKILL_EVENT_TYPES:
        apply_skill_event(records, envelope.body)


__all__ = [
    "PLATFORM",
    "PlatformSkills",
    "SkillStore",
    "TENANT",
    "USER",
    "VisibleSkill",
]
