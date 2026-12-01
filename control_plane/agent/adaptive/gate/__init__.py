"""The gate: what a tool version must pass before it can serve."""

from control_plane.agent.adaptive.gate.pipeline import DefaultGate, check_contract
from control_plane.agent.adaptive.gate.policy import ALLOWED_NEEDS, check_policy
from control_plane.agent.adaptive.gate.rules import DEFAULT_RULES, StaticRules
from control_plane.agent.adaptive.gate.static import check_source

__all__ = [
    "ALLOWED_NEEDS",
    "DEFAULT_RULES",
    "DefaultGate",
    "StaticRules",
    "check_contract",
    "check_policy",
    "check_source",
]
