"""Client packs step 6: the chat agent's selected-user persona comes from the
client pack's ``UserDirectory.selected_user_persona`` instead of importing
``libs.tenant_configs.<tenant>.user_seeder`` by path. Same answer as the old
lookup (copied below verbatim) for every tenant shape."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from control_plane.agent.context.builder import resolve_selected_user_persona
from control_plane.sdk import UserDirectory
from control_plane.tenancy import client_pack_extensions

GENE_LOOKUP = "libs.tenant_configs.gene.user_seeder.get_selected_user_context"


def _old_lookup(tenant_id, provider_user_id, fallback_persona):
    """``HarnessAgent._resolve_selected_user_persona`` before step 6."""
    if provider_user_id:
        try:
            mod = __import__(
                f"libs.tenant_configs.{tenant_id}.user_seeder",
                fromlist=["get_selected_user_context"],
            )
            get_ctx = getattr(mod, "get_selected_user_context", None)
            if get_ctx is not None:
                return get_ctx(
                    tenant_id,
                    provider_user_id,
                    default_persona=fallback_persona or "tam",
                ).persona
        except (ImportError, AttributeError):
            pass
    return fallback_persona


def _new_lookup(tenant_id, provider_user_id, fallback_persona):
    return resolve_selected_user_persona(tenant_id, provider_user_id, fallback_persona)


@pytest.mark.parametrize(
    "tenant_id", ["clienta", "gene", "CLIENTA", "GENE", " gene", "unknown", ""]
)
@pytest.mark.parametrize("provider_user_id", [None, "", "rep-1"])
@pytest.mark.parametrize("fallback", [None, "tam", "msl"])
def test_same_persona_as_the_old_lookup(tenant_id, provider_user_id, fallback):
    with patch(GENE_LOOKUP) as gene_lookup:
        gene_lookup.side_effect = lambda t, u, default_persona: SimpleNamespace(
            persona=f"resolved:{t}:{u}:{default_persona}"
        )
        old = _old_lookup(tenant_id, provider_user_id, fallback)
        old_calls = gene_lookup.call_args_list[:]
        gene_lookup.reset_mock()
        new = _new_lookup(tenant_id, provider_user_id, fallback)
        assert new == old
        assert gene_lookup.call_args_list == old_calls


def test_clienta_has_no_lookup():
    directory = client_pack_extensions("clienta").get(UserDirectory)
    assert directory.selected_user_persona("clienta", "rep-1", "tam") is None


def test_gene_calls_the_old_function():
    with patch(GENE_LOOKUP, return_value=SimpleNamespace(persona="msl")) as lookup:
        directory = client_pack_extensions("gene").get(UserDirectory)
        assert directory.selected_user_persona("gene", "rep-1", "tam") == "msl"
    lookup.assert_called_once_with("gene", "rep-1", default_persona="tam")


def test_gene_lookup_errors_still_fall_back():
    with patch(GENE_LOOKUP, side_effect=AttributeError("boom")):
        assert _new_lookup("gene", "rep-1", "tam") == "tam"


AGENT = "control_plane.agent.context.builder"


def test_a_pack_without_a_user_directory_keeps_the_persona():
    """A pack that registers no UserDirectory (MissingExtension, a LookupError)
    falls back as the old by-path import did for a missing module."""
    from control_plane.sdk import ExtensionRegistry

    with patch(f"{AGENT}.client_pack_extensions", return_value=ExtensionRegistry()):
        assert _new_lookup("gene", "rep-1", "msl") == "msl"
        assert _new_lookup("gene", "rep-1", None) is None


@pytest.mark.parametrize("error", [KeyError("boom"), RuntimeError("boom")])
def test_other_errors_inside_the_lookup_still_raise(error):
    """As the old code: only ImportError / AttributeError raised by the lookup
    itself fall back; anything else (a LookupError included) propagates."""
    with patch(GENE_LOOKUP, side_effect=error):
        with pytest.raises(type(error)):
            _old_lookup("gene", "rep-1", "tam")
        with pytest.raises(type(error)):
            _new_lookup("gene", "rep-1", "tam")
