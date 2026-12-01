"""Learning configuration. Off by default: ``AdaptiveServices.learning`` is
``None`` until a deployment passes a ``LearningConfig`` (a client pack builds it
from its config with ``from_mapping``; this module reads no environment)."""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Optional


@dataclasses.dataclass(frozen=True)
class LearningConfig:
    #: record args/outputs/request/answer in the run log (the learner's input)
    capture_traces: bool = True
    #: expose the read-only ``skill`` tool and the skill index in the prompt
    skills: bool = True
    #: "off" | "hint" (best matches' descriptions) | "load" (bodies of clear
    #: matches) | "route" (a model picks which skills fit, bodies loaded)
    prefetch: str = "hint"
    #: skills offered to the router (the best by retrieval)
    route_pool: int = 30
    #: share of the request's term weight a skill must match to be prefetched
    prefetch_min_coverage: float = 0.45
    prefetch_k: int = 2
    prefetch_body_tokens: int = 1200
    search_k: int = 5
    #: skill retrieval: "hybrid" (BM25 + embeddings when an embedder is wired;
    #: measured best, DESIGN H4) or "lexical". Fusion: min-max scaled weighted sum
    retrieval: str = "hybrid"
    embedding_model: str = "text-embedding-3-small"
    fusion_emb_weight: float = 0.7
    #: frozen core block: platform skills pinned by name, then by usage; hard max 20
    core_names: tuple[str, ...] = ()
    core_cap: int = 12
    #: bodies at or below this load whole; longer ones load by section
    small_body_tokens: int = 1500
    #: serve two versions of a skill to a share of runs (``SkillExperiments``);
    #: off: the layer never reads an experiment
    skill_ab: bool = False
    # --- learner (cost-bounded) ---
    max_runs_per_pass: int = 10
    max_proposals_per_run: int = 2
    #: tokens (in + out) one pass may spend, and one tenant per UTC day
    pass_token_budget: int = 120_000
    daily_token_budget: int = 600_000
    #: a run is only learned from when it took at least this many rounds
    #: (a one-round answer teaches nothing about procedure)
    min_rounds_to_learn: int = 2
    # --- gate ---
    gate_tasks: int = 8
    #: sequential gate: cumulative held-out task counts of each stage; it stops
    #: early when clearly harmful or clearly beneficial and extends while
    #: inconclusive. Early looks use stricter intervals (``gate_alphas``) so
    #: looking more than once does not inflate false promotion. () = one stage of
    #: ``gate_tasks``.
    gate_stages: tuple[int, ...] = (6, 12, 18)
    gate_alphas: tuple[float, ...] = (0.01, 0.025, 0.05)
    gate_epochs: int = 2
    #: coexistence tasks per candidate (the regression check needs >= 6 to
    #: count at all; 10 is two per neighbour domain)
    neighbour_tasks: int = 10
    #: a candidate with no gate verdict for this long was stranded by a crash
    recover_after_s: int = 900
    recover_attempts: int = 2
    #: counterfactual replicates per arm for the paired stale-skill test
    cf_replicates: int = 2
    # --- watch ---
    watch_window: int = 12
    watch_persist_cycles: int = 2

    def __post_init__(self) -> None:
        if self.prefetch not in ("off", "hint", "load", "route"):
            raise ValueError("prefetch is off, hint, load or route")
        if list(self.gate_stages) != sorted(set(self.gate_stages)):
            raise ValueError("gate_stages are increasing task counts")
        if self.retrieval not in ("hybrid", "lexical"):
            raise ValueError("retrieval is hybrid or lexical")
        if not 0.0 <= self.fusion_emb_weight <= 1.0:
            raise ValueError("fusion_emb_weight is 0..1")
        if not 1 <= self.core_cap <= 20:
            raise ValueError("core_cap is 1..20")

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> LearningConfig:
        data = dict(data or {})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown learning settings: {unknown}")
        for key in ("gate_stages", "gate_alphas"):
            if key in data:
                data[key] = tuple(data[key])
        if "core_names" in data:
            data["core_names"] = tuple(data["core_names"])
        return cls(**data)


__all__ = ["LearningConfig"]
