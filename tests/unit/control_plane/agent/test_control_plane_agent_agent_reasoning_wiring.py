"""Copied from ``tests/unit/workflow/test_agent_reasoning_wiring.py``, pointed at
the agent harness (the orchestration builds the turn's model). The Polaris parts
are not copied (Polaris HQ is removed); the chat agent's guard is kept.

The chat agent must source its reasoning config from one place: it used to
hardcode its own ``reasoning`` dict with ``summary: "auto"`` at
``effort: "low"``.
"""

from pathlib import Path

import control_plane.agent.orchestration as agent_module
import control_plane.agent.runtime.langgraph_agent as runtime_module

_AGENT = Path(agent_module.__file__)


def test_agent_does_not_hardcode_a_summary():
    assert '"summary": "auto"' not in _AGENT.read_text()
    assert '"summary": "auto"' not in Path(runtime_module.__file__).read_text()


def test_agent_imports_the_shared_helper():
    assert "reasoning_for_turn" in _AGENT.read_text()
