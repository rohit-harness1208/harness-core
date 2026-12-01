"""Owner-facing registry actions: the only place a decision is recorded.

The agent cannot reach this (its ``registry`` op is read-only); a person, an
admin API or a scheduled maintenance job calls it. Every action is an event
bound to an exact content hash, so approving a description approves exactly
that content and the audit log shows who decided what they saw. The agent, the
learner, the gate and the watchdogs may not decide (``FORBIDDEN_APPROVERS``),
and a version's own author may not enable it.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import (
    InvalidRequest,
    NotPermitted,
    ToolNotFound,
)
from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.domain.policy import FORBIDDEN_APPROVERS
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import (
    ToolRecord,
    ToolState,
    VersionStatus,
)
from control_plane.agent.adaptive.forge import Forge
from control_plane.agent.adaptive.ports import Clock, IdGen, ToolStore
from control_plane.agent.adaptive.registry.config import RegistryConfig
from control_plane.agent.adaptive.registry.domain.ab import Guardrails, decide
from control_plane.agent.adaptive.registry.domain.events import (
    TIERS,
    RegistryDecisionEvent,
    RegistryEvalEvent,
    RegistryExperimentEvent,
    RegistryMetaEvent,
)
from control_plane.agent.adaptive.registry.domain.fold import Arm
from control_plane.agent.adaptive.registry.domain.govern import visible_diff
from control_plane.agent.adaptive.registry.policy import RegistryView
from control_plane.agent.adaptive.registry.reports import RegistryReports

SERVABLE = (VersionStatus.TESTED, VersionStatus.DEPRECATED, VersionStatus.ACTIVE)


class RegistryAdmin:
    def __init__(
        self,
        *,
        store: ToolStore,
        scope: Scope,
        forge: Forge,
        view: RegistryView,
        reports: RegistryReports,
        config: RegistryConfig,
        clock: Clock,
        ids: IdGen,
        skills: Any = None,
    ) -> None:
        self.store, self.scope, self.forge = store, scope, forge
        self.view, self.reports, self.config = view, reports, config
        self.clock, self.ids, self.skills = clock, ids, skills
        self.actor = Actor("registry")

    # ---------- plumbing ----------

    async def _emit(self, body: Any) -> None:
        await self.store.append(
            self.scope, [Event(self.ids.new_id(), body)], actor=self.actor
        )

    async def _record(self, name: str) -> ToolRecord:
        record = (await self.store.load(self.scope)).records.get(name)
        if record is None:
            raise ToolNotFound(f"no tool named {name!r} in this scope")
        return record

    async def _author_of(self, version_hash: str) -> str:
        return (await self.view.fold(self.scope)).author_of.get(version_hash, "")

    async def _check_person(self, by: str, version_hash: str = "") -> None:
        if not by or by in FORBIDDEN_APPROVERS:
            raise NotPermitted(f"{by!r} may not decide", hint="a person decides")
        author = await self._author_of(version_hash) if version_hash else ""
        if author and author == by:
            raise NotPermitted(
                "the author of a version may not enable or approve it",
                hint="another person with ownership does",
            )

    # ---------- ownership ----------

    async def set_meta(
        self,
        *,
        kind: str = "tool",
        name: str,
        owner: str,
        by: str,
        team: str = "",
        scope: str = "user",
        tier: str = "experimental",
    ) -> None:
        if tier not in TIERS:
            raise InvalidRequest(f"tier is one of {TIERS}")
        if not owner:
            raise InvalidRequest("an entry needs an owner")
        await self._emit(RegistryMetaEvent(kind, name, owner, team, scope, tier, by))

    # ---------- enabling and approving ----------

    async def enable(
        self, name: str, *, by: str, hash: Optional[str] = None, reason: str = ""
    ) -> dict[str, Any]:
        record = await self._record(name)
        version = record.active
        if hash is not None:
            entry = next((e for e in record.entries if e.version.hash == hash), None)
            if entry is None or entry.status not in SERVABLE:
                raise InvalidRequest("that hash is not a servable version of this tool")
            version = entry.version
        if version is None:
            raise ToolNotFound(f"{name!r} has no active version")
        await self._check_person(by, version.hash)
        fold = await self.view.fold(self.scope)
        if version.hash in fold.rejected.get(("tool", name), set()):
            raise NotPermitted("this exact version was rejected")
        pinned = next(
            (
                e.version
                for e in record.entries
                if e.version.hash == fold.pinned.get(("tool", name))
            ),
            None,
        )
        await self._emit(
            RegistryDecisionEvent(
                "tool",
                name,
                version.hash,
                "approve" if pinned else "enable",
                by,
                reason,
                visible_diff(pinned, version),
            )
        )
        return {"name": name, "hash": version.hash[:16], "version": version.number}

    approve = enable  # approving a pending description diff is enabling that hash

    async def disable(self, name: str, *, by: str, reason: str = "") -> None:
        await self._check_person(by)
        record = await self._record(name)
        await self._emit(
            RegistryDecisionEvent(
                "tool", name, record.latest.hash, "disable", by, reason
            )
        )

    async def reject(self, name: str, *, by: str, reason: str = "") -> dict[str, Any]:
        """Refuse the active version's hash for good and roll back to the
        approved version when there is one."""
        record = await self._record(name)
        active = record.active
        if active is None:
            raise ToolNotFound(f"{name!r} has no active version")
        await self._check_person(by)
        await self._emit(
            RegistryDecisionEvent("tool", name, active.hash, "reject", by, reason)
        )
        fold = await self.view.fold(self.scope)
        pin = fold.pinned.get(("tool", name))
        target = next(
            (e.version for e in record.entries if e.version.hash == pin), None
        )
        rolled: Optional[dict[str, Any]] = None
        if target is not None and target.hash != active.hash:
            rolled = await self.forge.handle(
                {
                    "op": "rollback",
                    "name": name,
                    "version": target.number,
                    "reason": f"rejected: {reason}",
                }
            )
        return {"rejected": active.hash[:16], "rolled_back": rolled}

    # ---------- stale and dead ----------

    async def archive_stale(
        self, *, by: str = "registry-maintenance", dry_run: bool = False
    ) -> dict[str, Any]:
        """Archive stale or dead entries (reversible: tools are soft-deleted
        with their versions kept, skills archived), at most
        ``archive_max_per_pass`` per call, never pinned names or the platform
        and core tiers."""
        found = await self.reports.stale()
        fold = await self.reports.fold()
        moved: list[dict[str, Any]] = []
        for row in found:
            if len(moved) >= self.config.archive_max_per_pass:
                break
            key = (row["kind"], row["name"])
            meta = fold.meta.get(key)
            if row["name"] in self.config.pinned or (
                meta and meta.tier in ("platform", "core")
            ):
                continue
            if dry_run:
                moved.append(row)
                continue
            reason = f"{row['health']}: unused or failing past the retention rule"
            if row["kind"] == "tool":
                res = await self.forge.handle(
                    {"op": "delete", "name": row["name"], "reason": reason}
                )
                if not res.get("ok"):
                    continue
            elif self.skills is not None:
                from control_plane.agent.adaptive.learning.domain.skill import (
                    SkillState,
                )

                rec = await self.skills.record(self.scope, row["name"])
                entry = rec.active_entry if rec else None
                if entry is None:
                    continue
                await self.skills.move(
                    self.scope,
                    row["name"],
                    entry.version.number,
                    SkillState.ARCHIVED,
                    by=by,
                    reason=reason,
                )
            else:
                continue
            await self._emit(
                RegistryDecisionEvent(
                    row["kind"], row["name"], "", "archive", by, reason
                )
            )
            moved.append(row)
        return {"archived": moved, "considered": len(found), "dry_run": dry_run}

    async def restore(self, name: str, *, by: str) -> dict[str, Any]:
        await self._check_person(by)
        res = await self.forge.handle(
            {"op": "rollback", "name": name, "reason": f"restored by {by}"}
        )
        if res.get("ok"):
            await self._emit(RegistryDecisionEvent("tool", name, "", "restore", by, ""))
        return res

    # ---------- continuous evals ----------

    async def run_evals(self) -> dict[str, Any]:
        """Re-run declared checks of active tools, least recently evaluated
        first, at most ``eval_max_per_pass``; each result is an event that
        feeds the authors' feedback."""
        record_map = (await self.store.load(self.scope)).records
        fold = await self.view.fold(self.scope)
        names = sorted(
            (n for n, r in record_map.items() if r.state is ToolState.ACTIVE),
            key=lambda n: (("tool", n) in fold.evals, n),
        )[: self.config.eval_max_per_pass]
        ran = failing = 0
        for name in names:
            res = await self.forge.handle({"op": "test", "name": name})
            if not res.get("ok"):
                continue
            tests = res.get("tests", [])
            passed = sum(1 for t in tests if t.get("passed"))
            failures = tuple(
                f"{t.get('name')}: {t.get('message', '')}"[:200]
                for t in tests
                if not t.get("passed")
            )
            ran += 1
            failing += 1 if passed < len(tests) or not res.get("passed", True) else 0
            await self._emit(
                RegistryEvalEvent(
                    "tool", name, res["tool"]["hash"], passed, len(tests), 0, failures
                )
            )
        return {"ran": ran, "failing": failing}

    # ---------- A/B ----------

    async def start_experiment(
        self,
        name: str,
        *,
        b_version: int,
        by: str,
        split_b: float = 0.5,
        guardrails: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        await self._check_person(by)
        record = await self._record(name)
        a = record.active
        if a is None:
            raise ToolNotFound(f"{name!r} has no active version")
        entry = record.entry(b_version)
        if entry.version.hash == a.hash or entry.status not in SERVABLE:
            raise InvalidRequest("B must be another version that passed the gate")
        if not 0 < split_b < 1:
            raise InvalidRequest("split_b is between 0 and 1")
        fold = await self.view.fold(self.scope)
        if any(
            e.name == name and e.state == "started" for e in fold.experiments.values()
        ):
            raise InvalidRequest(f"{name!r} already has a running experiment")
        exp_id = self.ids.new_id()
        await self._emit(
            RegistryExperimentEvent(
                exp_id,
                "tool",
                name,
                a.hash,
                entry.version.hash,
                split_b,
                "started",
                by,
                guardrails=Guardrails.from_dict(dict(guardrails or {})).to_dict(),
            )
        )
        return {"experiment": exp_id, "a": a.number, "b": b_version}

    async def settle_experiment(
        self, experiment: str, *, by: str = "registry-maintenance"
    ) -> dict[str, Any]:
        """Compute the verdict in code and act on it: stop on a guardrail,
        promote B (re-gated rollback to it) or keep A. Returns the verdict;
        an undecided experiment is left running."""
        fold = await self.view.fold(self.scope)
        exp = fold.experiments.get(experiment)
        if exp is None or exp.state != "started":
            raise InvalidRequest("no such running experiment")
        use = fold.usage.get((exp.kind, exp.name))
        arm_a = (use.arms.get(exp.a_hash) if use else None) or Arm()
        arm_b = (use.arms.get(exp.b_hash) if use else None) or Arm()
        verdict = decide(arm_a, arm_b, Guardrails.from_dict(exp.guardrails))
        out: dict[str, Any] = {
            "action": verdict.action,
            "reasons": list(verdict.reasons),
            "a": {"n": arm_a.n, "success": round(arm_a.success, 3)},
            "b": {"n": arm_b.n, "success": round(arm_b.success, 3)},
        }
        if not verdict.decided:
            return out
        if verdict.action == "promote_b":
            record = await self._record(exp.name)
            number = next(
                e.version.number for e in record.entries if e.version.hash == exp.b_hash
            )
            rolled = await self.forge.handle(
                {
                    "op": "rollback",
                    "name": exp.name,
                    "version": number,
                    "reason": "experiment winner",
                }
            )
            out["promoted"] = rolled.get("ok", False)
            if not rolled.get("ok"):
                verdict_state, winner = "stopped", "a"
            else:
                verdict_state, winner = "decided", "b"
        else:
            verdict_state = (
                "stopped" if verdict.action == "stop_guardrail" else "decided"
            )
            winner = "a"
        await self._emit(
            RegistryExperimentEvent(
                exp.experiment,
                exp.kind,
                exp.name,
                exp.a_hash,
                exp.b_hash,
                exp.split_b,
                verdict_state,
                by,
                "; ".join(verdict.reasons),
                None,
                winner,
            )
        )
        out["state"], out["winner"] = verdict_state, winner
        return out


__all__ = ["RegistryAdmin"]
