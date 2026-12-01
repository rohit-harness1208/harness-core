"""Copied from ``tests/unit/workflow/test_reasoning_config.py``, pointed at its control_plane copy (moved from the old orchestration feature)."""

"""Reasoning-summary streaming config.

The frontend's live "thinking" timeline is driven entirely by
``reasoning_delta`` stream events, which only exist when OpenAI returns a
non-empty reasoning *summary*. These tests pin the config that decides
whether a summary is requested at all.

Summaries are only requested in dev/qa/local; every other environment
(prod, and an unset or unexpected ``ENVIRONMENT``) gets none, so reasoning
text is never streamed, persisted, or displayed there.
"""

import pytest

from control_plane.agent.reasoning import (
    CHAT_REASONING,
    reasoning_for_source,
)
from control_plane.config import SettingsError


@pytest.fixture(autouse=True)
def _summary_environment(monkeypatch):
    """Default every test to an environment that shows reasoning, so the
    profile tests below exercise the full config. Prod behaviour is pinned
    separately in ``TestProdHidesReasoningSummary``."""
    monkeypatch.setenv("ENVIRONMENT", "dev")


class TestReasoningForSource:
    def test_chat_stays_on_low_effort(self):
        """Chat is pinned to ``low`` on purpose: ``medium`` is the only setting
        that makes reasoning reliable, and it costs ~49% more turn time. Latency
        is the higher priority, so a blank timeline on simple turns is accepted.
        Flipping this is a deliberate product call, not a tuning tweak."""
        assert reasoning_for_source("clienta")["effort"] == "low"

    def test_chat_still_requests_a_summary(self):
        """``low`` suppresses the summary on simple turns but not complex ones —
        dropping the ``summary`` key would suppress it on *every* turn."""
        assert reasoning_for_source("clienta")["summary"] == "auto"

    def test_unknown_source_falls_back_to_chat_profile(self):
        assert reasoning_for_source("some_new_surface") == CHAT_REASONING

    def test_none_source_falls_back_to_chat_profile(self):
        assert reasoning_for_source(None) == CHAT_REASONING

    def test_empty_source_falls_back_to_chat_profile(self):
        assert reasoning_for_source("") == CHAT_REASONING

    def test_every_profile_requests_a_summary(self):
        """A profile without a ``summary`` key yields no ``reasoning_delta``
        events at all, which silently blanks the FE timeline."""
        for source in ("clienta", None):
            config = reasoning_for_source(source)
            assert config.get("summary"), f"{source} requests no summary"
            assert config.get("effort"), f"{source} requests no effort"

    def test_returns_a_fresh_copy_each_call(self):
        """Callers hand this dict straight to ChatOpenAI and some stash it on
        ``self``; a shared dict would let one agent's mutation leak into the
        next agent constructed in the same process."""
        first = reasoning_for_source("clienta")
        first["effort"] = "mutated"
        assert reasoning_for_source("clienta")["effort"] == "low"

    def test_module_constants_are_not_returned_by_reference(self):
        returned = reasoning_for_source("clienta")
        returned["summary"] = "mutated"
        assert CHAT_REASONING["summary"] != "mutated"


class TestProdHidesReasoningSummary:
    """Reasoning text must never reach prod users: no summary is requested, so
    nothing is streamed as ``reasoning_delta``, persisted to history, or
    rebuilt by the FE on reload. Effort is untouched — the model reasons the
    same, it just returns no summary text."""

    @pytest.mark.parametrize("environment", ["dev", "qa", "local", " QA "])
    def test_summary_requested_in_non_prod(self, monkeypatch, environment):
        monkeypatch.setenv("ENVIRONMENT", environment)
        for source in ("clienta", None):
            assert reasoning_for_source(source)["summary"] == "auto"

    @pytest.mark.parametrize("environment", ["prod", "PROD", "production", "test"])
    def test_no_summary_outside_the_allow_list(self, monkeypatch, environment):
        monkeypatch.setenv("ENVIRONMENT", environment)
        for source in ("clienta", None):
            assert "summary" not in reasoning_for_source(source)

    def test_no_summary_when_environment_unset(self, monkeypatch):
        """Fail closed: a prod cell with a missing ``ENVIRONMENT`` must not
        leak reasoning."""
        monkeypatch.delenv("ENVIRONMENT", raising=False)
        # ENVIRONMENT is a required setting: the process fails closed at
        # startup (SettingsError) instead of running without it.
        with pytest.raises(SettingsError):
            reasoning_for_source("clienta")

    def test_no_summary_when_environment_blank(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "   ")
        with pytest.raises(SettingsError):
            reasoning_for_source("clienta")

    def test_prod_keeps_effort_unchanged(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "prod")
        assert reasoning_for_source("clienta") == {"effort": "low"}

    def test_prod_does_not_mutate_module_constants(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "prod")
        reasoning_for_source("clienta")
        assert CHAT_REASONING["summary"] == "auto"
