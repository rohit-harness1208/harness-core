"""``adaptive.skills`` / ``adaptive.learner`` in a client's config build the learning
services; with both off nothing is built."""

from types import SimpleNamespace

import pytest

from control_plane.agent.adaptive.store.memory import MemoryToolStore
from control_plane.agent.adaptive.system import SystemClock, UuidIds
from control_plane.agent.runtime import adaptive_learning
from control_plane.tenancy.domain.client_config import ClientConfig

SKILL = """---
name: weekly-plan
description: How to plan a rep's week.
when_to_use: Planning the week.
tags: [planning]
---
Start from the call plan, then the overdue tasks.
"""


def use(monkeypatch, tmp_path, adaptive):
    config = ClientConfig(name="acme", agent_runtime="deep_agent", adaptive=adaptive)
    monkeypatch.setattr(
        adaptive_learning, "get_tenant_context", lambda: SimpleNamespace(config=config)
    )
    monkeypatch.setattr(
        adaptive_learning,
        "pack_location",
        lambda name: SimpleNamespace(directory=tmp_path),
    )


def build():
    clock = SystemClock()
    return adaptive_learning.build_learning(MemoryToolStore(clock), UuidIds(), clock)


def test_off_by_default(monkeypatch, tmp_path):
    use(monkeypatch, tmp_path, {"enabled": True})
    assert build() is None


def test_skills_on_indexes_the_packs_skill_files(monkeypatch, tmp_path):
    (tmp_path / "skills" / "weekly-plan").mkdir(parents=True)
    (tmp_path / "skills" / "weekly-plan" / "SKILL.md").write_text(SKILL)
    use(monkeypatch, tmp_path, {"enabled": True, "skills": True})
    learning = build()
    assert learning is not None
    assert list(learning.skills.platform.versions) == ["weekly-plan"]
    assert learning.config.prefetch == "load" and learning.learner is None


@pytest.mark.parametrize("shorthand", [True, {"enabled": True, "prefetch": "hint"}])
def test_skills_accepts_a_boolean_shorthand_or_a_block(shorthand):
    config = ClientConfig(
        name="acme", agent_runtime="deep_agent", adaptive={"skills": shorthand}
    )
    assert config.adaptive.skills.enabled is True
