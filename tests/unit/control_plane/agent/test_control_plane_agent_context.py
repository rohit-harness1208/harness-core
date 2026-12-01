"""The turn's context and what is read from it (``agent.context.builder``).

Ported from the old ``HarnessAgent`` tests (``tests/unit/libs/test_agent.py``):
the constructor's fields, the data-freshness rows, the prompt-cache key and the
system prompt built once per run, now functions of the ``AgentContext``.
"""

import inspect
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from control_plane.agent.context import builder
from control_plane.agent.context.builder import (
    SystemPrompt,
    build_context,
    build_structured_data,
    file_display_name,
    prompt_cache_key,
    structured_data_refresh_log,
    tenant_config_safe,
)
from control_plane.agent.domain.requests import RunRequest
from control_plane.prompts.base import RenderedPrompt
from control_plane.tenancy import TenantConfigSource

MODULE = "control_plane.agent.context.builder"


@contextmanager
def _patch_extension(point, **mock_kwargs):
    """``client_extensions(tenant).get(point)`` gives the mock getter's result
    (or side effect); other points go to the real lookup."""
    getter = MagicMock(**mock_kwargs)
    outer = builder.client_extensions

    def client_extensions(tenant_id):
        def get(requested, *default):
            if requested is point:
                return getter(tenant_id)
            return outer(tenant_id).get(requested, *default)

        return SimpleNamespace(get=get)

    with patch(f"{MODULE}.client_extensions", client_extensions):
        yield getter


@contextmanager
def _patch_prompt_provider():
    """The client pack's prompt provider: ``get_system_prompt``'s return value
    is the rendered pre-call prompt (and counts the renders)."""
    mock_pp = MagicMock()
    provider = mock_pp.return_value

    def render(kind, ctx):
        assert kind == "pre_call"
        return RenderedPrompt(text=provider.get_system_prompt(), variant="test")

    provider.render.side_effect = render
    with patch(f"{MODULE}.get_extensions") as get_extensions:
        get_extensions.return_value.get.return_value = provider
        yield mock_pp


def _context(tenant_id="test-tenant", **kwargs):
    kwargs.setdefault("message", None)
    return build_context(RunRequest(tenant_id=tenant_id, **kwargs))


# ---------- the context (the old constructor's fields) ----------


class TestBuildContext:
    def test_defaults(self):
        ctx = _context()
        assert ctx.tenant_id == "test-tenant"
        assert ctx.session_type == "text"
        assert ctx.existing_messages == []
        assert ctx.session_id is not None
        assert ctx.thread_id is not None
        assert ctx.session_metadata == {}

    def test_custom_params(self):
        ctx = _context(
            session_id="s1",
            session_type="VOICE",
            user_id="u1",
            provider_user_id="p1",
            user_role="admin",
            thread_id="t1",
            existing_messages=[{"role": "user"}],
            run_id="r1",
            user_email="e@x.com",
        )
        assert ctx.session_id == "s1"
        assert ctx.session_type == "voice"
        assert ctx.user_id == "u1"
        assert ctx.provider_user_id == "p1"
        assert ctx.user_role == "admin"
        assert ctx.thread_id == "t1"
        assert ctx.existing_messages == [{"role": "user"}]
        assert ctx.run_id == "r1"
        assert ctx.user_email == "e@x.com"
        assert ctx.run_config == {"configurable": {"thread_id": "t1"}}

    @pytest.mark.parametrize("metadata", [None, "x", ["a"]])
    def test_non_dict_session_metadata_becomes_empty(self, metadata):
        assert _context(session_metadata=metadata).session_metadata == {}

    def test_tenant_id_falls_back_to_the_data_tenant(self, use_data_tenant):
        use_data_tenant("clienta", name="playground")
        assert _context(tenant_id=None).tenant_id == "clienta"


# ---------- the data-freshness rows ----------


class TestFileDisplayName:
    def test_known_mapping(self):
        assert file_display_name("dim_hcp") == "HCP MDM Master"
        assert file_display_name("fact_sales") == "IQVIA Sales"
        assert file_display_name("fact_hcp_publications") == "HCP Publications"
        assert file_display_name("target_list") == "Target List"

    def test_unknown_file_returns_original(self):
        assert file_display_name("unknown_file") == "unknown_file"

    def test_case_insensitive_lookup(self):
        assert file_display_name("DIM_HCP") == "HCP MDM Master"


class TestStructuredDataRefreshLog:
    def test_calls_with_correct_doc_ids(self):
        lookup = MagicMock(return_value={})
        structured_data_refresh_log("user123", lookup)
        args = lookup.call_args[0][0]
        assert len(args) == 5
        assert all(
            a.startswith("data/structured/processed/filtered/user123/data/")
            for a in args
        )
        assert "data/structured/processed/filtered/user123/data/dim_hcp.csv" in args

    def test_returns_refresh_logs(self):
        expected = {"doc1": {"refreshTimestamp": 123}}
        assert structured_data_refresh_log("u1", lambda ids: expected) == expected

    def test_no_lookup_no_rows(self):
        assert structured_data_refresh_log("u1", None) == {}


class TestBuildStructuredData:
    def test_empty_provider_user_id(self):
        ctx = _context()
        assert build_structured_data(ctx, "") == []
        assert build_structured_data(ctx, None) == []

    def test_builds_structured_data_from_refresh_logs(self):
        lookup = MagicMock(
            return_value={
                "data/structured/processed/filtered/u1/data/dim_hcp.csv": {
                    "lastCheckTimestamp": 100,
                    "refreshTimestamp": 200,
                }
            }
        )
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = {}
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lookup
            )

        assert len(result) == 1
        assert result[0]["display_name"] == "HCP MDM Master"
        assert result[0]["refresh_log"]["refreshTimestamp"] == 200

    def test_skips_none_log_data(self):
        lookup = MagicMock(
            return_value={
                "data/structured/processed/filtered/u1/data/dim_hcp.csv": None
            }
        )
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = {}
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lookup
            )
        assert result == []

    def test_returns_empty_on_non_dict_refresh_logs(self):
        result = build_structured_data(
            _context(provider_user_id="u1"), "u1", MagicMock(return_value=None)
        )
        assert result == []

    def test_appends_tenant_config_display_entries(self):
        refresh_logs = {
            "data/structured/processed/filtered/u1/data/dim_hcp.csv": {
                "lastCheckTimestamp": 100,
                "refreshTimestamp": 200,
            }
        }
        config = {
            "structured_data_display": [
                {"display_name": "Custom Source", "refreshTimestamp": 500}
            ]
        }
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = config
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lambda ids: refresh_logs
            )
        assert len(result) == 2
        assert result[0]["display_name"] == "HCP MDM Master"
        assert result[1]["display_name"] == "Custom Source"
        assert result[1]["doc_id"] == "config:custom_source"

    def test_skips_config_entry_without_display_name(self):
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = {
                "structured_data_display": [{"refreshTimestamp": 500}]
            }
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lambda ids: {}
            )
        assert result == []

    def test_handles_tenant_config_lookup_error(self):
        with _patch_extension(TenantConfigSource, side_effect=LookupError("nope")):
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lambda ids: {}
            )
        assert result == []

    def test_handles_exception_gracefully(self):
        lookup = MagicMock(side_effect=Exception("db down"))
        assert (
            build_structured_data(_context(provider_user_id="u1"), "u1", lookup) == []
        )

    def test_csv_refresh_skipped_when_flag_disabled(self):
        """DB-backed tenants opt out of the dead CSV refresh-log lookup; the
        S3/DB call must not run, and config display entries still surface."""
        lookup = MagicMock()
        config = {
            "structured_data_csv_refresh_enabled": False,
            "structured_data_display": [
                {"display_name": "Wizard Sales", "refreshTimestamp": 900}
            ],
        }
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = config
            result = build_structured_data(
                _context(provider_user_id="u1"), "u1", lookup
            )

        lookup.assert_not_called()
        assert len(result) == 1
        assert result[0]["display_name"] == "Wizard Sales"
        assert result[0]["doc_id"] == "config:wizard_sales"

    def test_csv_refresh_runs_when_flag_absent(self):
        lookup = MagicMock(return_value={})
        with _patch_extension(TenantConfigSource) as mock_tcp:
            mock_tcp.return_value.get_tenant_config.return_value = {}
            build_structured_data(_context(provider_user_id="u1"), "u1", lookup)
        lookup.assert_called_once()

    def test_tenant_config_safe_returns_empty_on_error(self):
        with _patch_extension(TenantConfigSource, side_effect=LookupError("nope")):
            assert tenant_config_safe("test-tenant") == {}

    def test_a_tenant_builder_gets_the_old_four_keywords(self):
        """A REAL function, not a MagicMock: the builder's signature decides
        whether ``session_id`` is passed, and a mock's would not be a tenant's."""
        expected = [{"doc_id": "structured_db:dim_hcp"}]
        seen: dict = {}

        def tenant_builder(**kwargs):
            seen.update(kwargs)
            return expected

        tenant_builder.__signature__ = inspect.Signature(
            [
                inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY)
                for n in (
                    "provider_user_id",
                    "tenant_id",
                    "persona",
                    "include_tenant_config",
                )
            ]
        )
        lookup = MagicMock()
        ctx = _context(tenant_id="acme")
        ctx.persona = "msl"
        with patch(
            f"{MODULE}.tenant_structured_data_builder", return_value=tenant_builder
        ):
            result = build_structured_data(ctx, "jayasinj", lookup)

        assert result == expected
        assert seen == {
            "provider_user_id": "jayasinj",
            "tenant_id": "acme",
            "persona": "msl",
            "include_tenant_config": True,
        }
        lookup.assert_not_called()

    def test_a_builder_that_declares_session_id_receives_it(self):
        ctx = _context(tenant_id="acme", session_id="sess-42")
        seen: dict = {}

        def tenant_builder(
            provider_user_id,
            tenant_id,
            persona,
            include_tenant_config=True,
            session_id=None,
        ):
            seen.update(session_id=session_id)
            return ["row"]

        with patch(
            f"{MODULE}.tenant_structured_data_builder", return_value=tenant_builder
        ):
            assert build_structured_data(ctx, "rweis1") == ["row"]
        assert seen["session_id"] == "sess-42"


# ---------- the prompt-cache key ----------


class TestPromptCacheKey:
    def test_stable_per_rep(self):
        ctx = _context(provider_user_id="p1", tenant_id="clienta", source="polaris_hq")
        assert prompt_cache_key(ctx) == "clienta:polaris_hq:p1:nofocus"
        assert prompt_cache_key(ctx) == prompt_cache_key(ctx)

    def test_falls_back_when_identity_missing(self, use_data_tenant):
        use_data_tenant("clienta")
        key = prompt_cache_key(_context(tenant_id=None, provider_user_id=None))
        assert key.endswith(":chat:anon:nofocus")

    def test_tenant_falls_back_to_the_deployments(self, monkeypatch):
        ctx = _context(provider_user_id="p1")
        ctx.tenant_id = ""
        monkeypatch.setattr(f"{MODULE}.tenant_key", lambda: "gene")
        assert prompt_cache_key(ctx) == "gene:chat:p1:nofocus"

    def test_marks_a_flashcard_focused_turn(self):
        ctx = _context(
            provider_user_id="p1",
            tenant_id="clienta",
            session_metadata={
                "pre_selected_context": {"hcps": [{"hcp_name": "Aaron Henderson"}]}
            },
        )
        assert prompt_cache_key(ctx) == "clienta:chat:p1:focus"


# ---------- the system prompt, built once per run ----------


class TestSystemPrompt:
    def test_starts_empty(self):
        assert SystemPrompt(_context()).cached is None

    def test_built_once_across_round_trips(self):
        """The prompt (which re-runs the ~7s rep_context card query on QA) is
        assembled once and reused for every round-trip."""
        prompt = SystemPrompt(_context(provider_user_id="p1", tenant_id="t1"))
        with _patch_prompt_provider() as mock_pp:
            mock_pp.return_value.get_system_prompt.return_value = "Be helpful."
            messages = [prompt.message() for _ in range(3)]
            assert mock_pp.return_value.get_system_prompt.call_count == 1
        assert prompt.cached == "Be helpful."
        assert [m.content for m in messages] == ["Be helpful."] * 3
        assert prompt.for_model() == RenderedPrompt(text="Be helpful.", variant="test")

    def test_client_system_prompt_bypasses_provider(self):
        prompt = SystemPrompt(
            _context(provider_user_id="p1", client_system_prompt="Fixed prompt.")
        )
        with _patch_prompt_provider() as mock_pp:
            assert prompt.message().content == "Fixed prompt."
            assert prompt.message().content == "Fixed prompt."
            mock_pp.assert_not_called()
        assert prompt.cached is None
        assert prompt.for_model() == RenderedPrompt(
            text="Fixed prompt.", variant="client_system_prompt"
        )

    def test_the_prompt_is_the_client_pack_s_pre_call_prompt(self):
        from control_plane.prompts.context import Channel
        from control_plane.prompts.provider import BasePromptProvider

        provider = MagicMock()
        provider.render.return_value = RenderedPrompt(text="SYSTEM", variant="acme.v1")
        with patch(f"{MODULE}.get_extensions") as get_extensions:
            get_extensions.return_value.get.return_value = provider
            message = SystemPrompt(
                _context(tenant_id="acme", provider_user_id="rep-1")
            ).message()
        get_extensions.return_value.get.assert_called_once_with(BasePromptProvider)
        provider.build_context.assert_called_once_with(
            "rep-1", "acme", Channel.CHAT, focus=None
        )
        (kind, ctx), _ = provider.render.call_args
        assert kind == "pre_call"
        assert ctx is provider.build_context.return_value
        assert message.content == "SYSTEM"
