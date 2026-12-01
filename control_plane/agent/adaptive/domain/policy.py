"""Capability policy as data, evaluated by a pure engine.

Rules say what each ``(capability, op class)`` may do: ``allow``, ``ask`` (an
approval bound to the version's hash) or ``deny``. Evaluation is fail closed:
no matching rule or an unknown capability is ``deny``; ``deny`` beats ``ask``
beats ``allow``; and a floor in code, not in the rules, keeps every risky
capability from ever being a plain ``allow``.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import Iterable, Optional

from control_plane.agent.adaptive.domain.capability import Capability, OpClass, Risk

#: Identities that can never approve anything (the agent approving itself).
FORBIDDEN_APPROVERS = frozenset({"agent", "harness", "learner", "adaptive"})


class Effect(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


_STRENGTH = {Effect.ALLOW: 0, Effect.ASK: 1, Effect.DENY: 2}


@dataclasses.dataclass(frozen=True)
class Subject:
    capability: str
    op_class: OpClass = OpClass.READ


@dataclasses.dataclass(frozen=True)
class Decision:
    effect: Effect
    reason: str


@dataclasses.dataclass(frozen=True)
class Rule:
    """``capability``/``op_class`` None match any."""

    effect: Effect
    reason: str
    capability: Optional[str] = None
    op_class: Optional[OpClass] = None

    def matches(self, subject: Subject) -> bool:
        return (self.capability in (None, subject.capability)) and (
            self.op_class in (None, subject.op_class)
        )


PHASE1_RULES: tuple[Rule, ...] = (
    Rule(Effect.ALLOW, "internal: no outside effect", Capability.COMPUTE.value),
    Rule(Effect.ALLOW, "internal: renders a card", Capability.UI_HTML.value),
    Rule(Effect.ALLOW, "internal: renders a card", Capability.UI_REACT.value),
    Rule(
        Effect.ALLOW,
        "internal: shows a catalog surface",
        Capability.UI_DECLARATIVE.value,
    ),
    Rule(
        Effect.ALLOW,
        "internal: serves a sandboxed MCP App view (host-gated)",
        Capability.UI_MCP_APP.value,
    ),
    Rule(
        Effect.ASK,
        "reaches outside the harness; needs an approval bound to this version",
        Capability.IO_MEDIATED.value,
    ),
    Rule(
        Effect.ASK,
        "reads a credential; needs an approval bound to this version",
        Capability.SECRETS_READ.value,
    ),
    Rule(
        Effect.ASK,
        "changes an external system; needs an approval bound to this version",
        Capability.WRITE_EXTERNAL.value,
    ),
)


def rules_for(policy: str = "ask", new_tools: str = "auto") -> tuple[Rule, ...]:
    """``PHASE1_RULES`` as a client's ``adaptive.approvals`` config asks for them.

    ``policy``: what happens to a RISKY capability (outside io, secrets, writes): ``ask``
    sends it to a person (an approval bound to the version's hash); ``deny`` refuses it
    outright. ``new_tools``: ``auto`` lets a tool that passes the gate and its tests go
    live; ``person`` makes a person approve EVERY tool first, whatever it declares."""
    if policy not in ("ask", "deny") or new_tools not in ("auto", "person"):
        raise ValueError(f"unknown approvals policy {policy!r} / {new_tools!r}")
    rules = []
    for rule in PHASE1_RULES:
        if rule.effect is Effect.ASK and policy == "deny":
            rule = dataclasses.replace(
                rule, effect=Effect.DENY, reason="the client's approvals policy is deny"
            )
        elif rule.effect is Effect.ALLOW and new_tools == "person":
            rule = dataclasses.replace(
                rule,
                effect=Effect.ASK,
                reason="a person approves every tool before it is live",
            )
        rules.append(rule)
    return tuple(rules)


class PolicyEngine:
    """Evaluates a ``Subject`` against rules; unknown means deny."""

    def __init__(self, rules: Iterable[Rule] = PHASE1_RULES) -> None:
        self.rules = tuple(rules)

    def evaluate(self, subject: Subject) -> Decision:
        try:
            capability = Capability(subject.capability)
        except ValueError:
            return Decision(Effect.DENY, f"unknown capability {subject.capability!r}")
        matched = [rule for rule in self.rules if rule.matches(subject)]
        if not matched:
            return Decision(Effect.DENY, "no rule allows this (default deny)")
        strongest = max(matched, key=lambda rule: _strength(rule))
        effect = strongest.effect
        if capability.risk is Risk.RISKY and effect is Effect.ALLOW:
            return Decision(Effect.ASK, "risky capabilities are never allowed outright")
        return Decision(effect, strongest.reason)


def _strength(rule: Rule) -> int:
    return _STRENGTH[rule.effect]


__all__ = [
    "Decision",
    "Effect",
    "FORBIDDEN_APPROVERS",
    "PHASE1_RULES",
    "PolicyEngine",
    "Rule",
    "rules_for",
    "Subject",
]
