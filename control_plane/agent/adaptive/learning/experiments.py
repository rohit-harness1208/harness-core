"""Serving two versions of one skill to a controlled share of runs.

Config-gated (``LearningConfig.skill_ab``, off by default: with it off the skill
layer never reads an experiment and behaves exactly as before). One experiment
per skill: A is the active version, B is another version a person chose to try
(a candidate, one waiting for review, or an older one). Per run the layer asks
``apply`` which version this run sees; the model is never told there is an
experiment, it just reads the skill it was given.

- Assignment is a hash of experiment and unit, so it is sticky: the unit is the
  user (default; a user stays in one arm across runs) or the run. The layer
  resolves skills once per turn, so a run never switches arm mid-run, and a
  stopped experiment sends every later run to A.
- Every assignment is an exposure event in the experiment's scope log
  (hash-chained like everything else). If the exposure cannot be written the
  run gets A: nothing is served unlogged.
- Results come from ``record_run_result`` (a code-measured success, latency,
  error) or from ``skill_outcome`` events of the experiment's own hashes.
- ``record_run_result`` also checks the guardrails and, on harm, stops the
  experiment and logs why. ``settle`` computes the verdict in code and promotes a
  winning B through ``SkillStore.approve``, which needs a person (never the
  agent, learner or gate, and never the version's author).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional

from control_plane.agent.adaptive.domain.errors import (
    InvalidRequest,
    NotPermitted,
    VersionNotFound,
)
from control_plane.agent.adaptive.domain.events import Actor, Event
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.domain.promotion import check_approver
from control_plane.agent.adaptive.learning.domain.skill import SkillState
from control_plane.agent.adaptive.learning.domain.skill_ab import (
    STICKY,
    AbFold,
    AbGuardrails,
    Experiment,
    SkillExperimentEvent,
    SkillExposureEvent,
    SkillTrialEvent,
    assign,
    decide,
    report,
    user_hash,
)
from control_plane.agent.adaptive.learning.skills import SkillStore, VisibleSkill


@dataclasses.dataclass(frozen=True)
class Assignment:
    experiment: str
    scope: Scope
    skill: str
    arm: str
    run_id: str


def _layers(scope: Scope) -> list[Scope]:
    return [scope.tenant_scope()] + ([] if scope.is_tenant else [scope])


class SkillExperiments:
    def __init__(self, skills: SkillStore) -> None:
        self.skills = skills
        self._cache: dict[str, tuple[int, AbFold]] = {}

    # ---------- reads ----------

    async def fold(self, scope: Scope) -> AbFold:
        """The scope's experiments (incremental: only new events are folded)."""
        last, fold = self._cache.get(scope.key, (0, AbFold()))
        for envelope in await self.skills.store.read_log(scope, after_seq=last):
            fold.apply(envelope)
            last = envelope.seq
        self._cache[scope.key] = (last, fold)
        return fold

    async def analyze(self, scope: Scope, experiment: str) -> dict[str, Any]:
        exp = await self._exp(scope, experiment)
        a, b = exp.arms()
        verdict = decide(a, b, AbGuardrails.from_dict(exp.spec.guardrails))
        return {
            "experiment": experiment,
            "skill": exp.spec.skill,
            "state": exp.state,
            "split_b": exp.spec.split_b,
            "sticky": exp.spec.sticky,
            **report(a, b, verdict),
        }

    async def _exp(self, scope: Scope, experiment: str) -> Experiment:
        exp = (await self.fold(scope)).experiments.get(experiment)
        if exp is None:
            raise InvalidRequest(f"no experiment {experiment!r} in this scope")
        return exp

    # ---------- lifecycle ----------

    async def _emit(self, scope: Scope, body: Any, actor: Actor, event_id: str) -> None:
        await self.skills.store.append(scope, [Event(event_id, body)], actor=actor)

    async def start(
        self,
        scope: Scope,
        name: str,
        *,
        b_version: int,
        by: str,
        split_b: float = 0.5,
        sticky: str = "user",
        guardrails: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Begin serving version ``b_version`` of ``name`` to ``split_b`` of the
        runs. A person starts it (the agent, learner and gate may not)."""
        refusal = check_approver(by, "")
        if refusal:
            raise NotPermitted(refusal)
        if sticky not in STICKY:
            raise InvalidRequest(f"sticky is one of {STICKY}")
        if not 0 < split_b < 1:
            raise InvalidRequest("split_b is between 0 and 1")
        record = await self.skills.record(scope, name)
        if record is None or record.active_entry is None:
            raise VersionNotFound(f"skill {name!r} has no active version here")
        a = record.active_entry.version
        entry = record.entry(b_version)
        if entry.version.hash == a.hash or entry.state in (
            SkillState.ACTIVE,
            SkillState.REJECTED,
        ):
            raise InvalidRequest("B must be another version that was not rejected")
        if (await self.fold(scope)).running_for(name) is not None:
            raise InvalidRequest(f"skill {name!r} already has a running experiment")
        exp_id = f"skx-{name}-{a.number}v{b_version}-{self.skills.ids.new_id()[:8]}"
        await self._emit(
            scope,
            SkillExperimentEvent(
                experiment=exp_id,
                skill=name,
                a_version=a.number,
                a_hash=a.hash,
                b_version=b_version,
                b_hash=entry.version.hash,
                split_b=split_b,
                sticky=sticky,
                state="started",
                by=by,
                guardrails=AbGuardrails.from_dict(dict(guardrails or {})).to_dict(),
            ),
            Actor(by),
            f"skx:{exp_id}:start",
        )
        return {"experiment": exp_id, "a": a.number, "b": b_version}

    async def _close(
        self,
        scope: Scope,
        exp: Experiment,
        state: str,
        by: str,
        winner: str,
        reason: str,
        rep: dict,
    ) -> None:
        await self._emit(
            scope,
            dataclasses.replace(
                exp.spec,
                state=state,
                by=by,
                reason=reason,
                winner=winner,
                report=rep,
            ),
            Actor(by),
            f"skx:{exp.spec.experiment}:{state}",
        )

    async def stop(
        self, scope: Scope, experiment: str, *, by: str, reason: str = "stopped"
    ) -> None:
        """End it by hand: every later run gets A."""
        exp = await self._exp(scope, experiment)
        if not exp.running:
            return
        a, b = exp.arms()
        verdict = decide(a, b, AbGuardrails.from_dict(exp.spec.guardrails))
        await self._close(scope, exp, "stopped", by, "a", reason, report(a, b, verdict))

    async def settle(
        self, scope: Scope, experiment: str, *, approver: str
    ) -> dict[str, Any]:
        """The code's verdict, acted on: promote B through the gated approval
        path (a person is required, bound to B's hash), keep A, or leave an
        undecided experiment running."""
        exp = await self._exp(scope, experiment)
        if not exp.running:
            raise InvalidRequest("this experiment is not running")
        a, b = exp.arms()
        verdict = decide(a, b, AbGuardrails.from_dict(exp.spec.guardrails))
        rep = report(a, b, verdict)
        out: dict[str, Any] = dict(rep)
        if not verdict.decided:
            out["state"] = "started"
            return out
        reason = "; ".join(verdict.reasons)
        s = exp.spec
        if verdict.action == "promote_b":
            await self.skills.approve(
                scope,
                s.skill,
                s.b_version,
                approver=approver,
                expected_hash=s.b_hash,
                reason=f"experiment {experiment}: {reason}",
            )
            await self._close(scope, exp, "decided", approver, "b", reason, rep)
            out.update(state="decided", winner="b")
        else:
            state = "stopped" if verdict.action == "stop_guardrail" else "decided"
            await self._close(scope, exp, state, approver, "a", reason, rep)
            out.update(state=state, winner="a")
        return out

    # ---------- serving ----------

    async def apply(
        self,
        scope: Scope,
        visible: Mapping[str, VisibleSkill],
        *,
        run_id: str,
    ) -> tuple[dict[str, VisibleSkill], list[Assignment]]:
        """``visible`` with B swapped in where this run is in arm B, and the
        assignments made. The exposure is logged before B is served."""
        out = dict(visible)
        made: list[Assignment] = []
        for layer_scope in _layers(scope):
            fold = await self.fold(layer_scope)
            for exp in list(fold.experiments.values()):
                s = exp.spec
                current = out.get(s.skill)
                if not exp.running or current is None:
                    continue
                if current.version.hash != s.a_hash:
                    continue  # another version is what this scope sees
                by_user = s.sticky == "user" and scope.user_id is not None
                unit = scope.user_id if by_user else run_id
                arm = assign(s.experiment, unit or run_id, s.split_b)
                try:
                    await self._emit(
                        layer_scope,
                        SkillExposureEvent(
                            experiment=s.experiment,
                            skill=s.skill,
                            arm=arm,
                            hash=s.b_hash if arm == "b" else s.a_hash,
                            run_id=run_id,
                            unit="user" if by_user else "run",
                            user_hash=user_hash(s.experiment, scope.user_id or ""),
                        ),
                        Actor("adaptive", run_id),
                        f"skx:{s.experiment}:x:{run_id}",
                    )
                except Exception:
                    continue  # not logged: not served, the run gets A
                if arm == "b":
                    record = await self.skills.record(layer_scope, s.skill)
                    if record is None:
                        continue
                    version = record.entry(s.b_version).version
                    if version.hash != s.b_hash:
                        continue
                    out[s.skill] = VisibleSkill(
                        version, current.origin, current.helpful, current.harmful
                    )
                made.append(Assignment(s.experiment, layer_scope, s.skill, arm, run_id))
        return out, made

    async def record_run_result(
        self,
        scope: Scope,
        run_id: str,
        *,
        success: bool,
        ms: int = 0,
        error: bool = False,
        note: str = "",
    ) -> list[dict[str, Any]]:
        """Attribute a measured result to the arm(s) this run was exposed to,
        then check the guardrails: on harm the experiment is stopped (logged)
        and later runs get A. Returns what happened per experiment."""
        done: list[dict[str, Any]] = []
        for layer_scope in _layers(scope):
            fold = await self.fold(layer_scope)
            for exp in list(fold.experiments.values()):
                arm = exp.exposures.get(run_id)
                if arm is None or not exp.running:
                    continue
                s = exp.spec
                await self._emit(
                    layer_scope,
                    SkillTrialEvent(
                        s.experiment, run_id, arm, success, ms, error, note
                    ),
                    Actor("adaptive", run_id),
                    f"skx:{s.experiment}:t:{run_id}",
                )
                exp = (await self.fold(layer_scope)).experiments[s.experiment]
                a, b = exp.arms()
                verdict = decide(a, b, AbGuardrails.from_dict(s.guardrails))
                row: dict[str, Any] = {
                    "experiment": s.experiment,
                    "arm": arm,
                    "action": verdict.action,
                }
                if verdict.action == "stop_guardrail" and exp.running:
                    await self._close(
                        layer_scope,
                        exp,
                        "stopped",
                        "guardrail",
                        "a",
                        "; ".join(verdict.reasons),
                        report(a, b, verdict),
                    )
                    row["stopped"] = True
                done.append(row)
        return done


__all__ = ["Assignment", "SkillExperiments"]
