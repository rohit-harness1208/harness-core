"""The chat agent finds the client's data-freshness builder through the
``StructuredDataRefresh`` extension point (client packs step 3c), as it found the
old per-tenant ``structured_data_refresh_metadata`` module by path:

- J&J: the pack's builder (it declares ``session_id``, so the agent passes it);
- Gene: the old module's own function (no ``session_id``), through the
  temporary adapter in ``clients/gene/legacy_providers.py``;
- a pack without the point: None, silently (a missing module);
- a tenant that is not a client, or a builder that fails to load: a warning and
  None (the old import error path).
"""

import logging

import pytest

import control_plane.agent.context.builder as agent_module
from control_plane.agent.context.builder import tenant_structured_data_builder
from control_plane.agent.context.models import StructuredDataRefresh
from control_plane.tenancy.domain.extensions import ExtensionRegistry
from control_plane.tenancy.domain.optional_kwargs import optional_kwargs


def _builder(tenant_id):
    return tenant_structured_data_builder(tenant_id)


def test_clienta_gets_the_pack_builder_with_the_session():
    from control_plane.clients.clienta.repositories.structured_data_refresh import (
        ClientAStructuredDataRefresh,
    )

    builder = _builder("clienta")
    assert isinstance(builder.__self__, ClientAStructuredDataRefresh)
    assert optional_kwargs(builder, session_id="s-1") == {"session_id": "s-1"}


def test_gene_gets_its_old_module_function_unchanged():
    from libs.tenant_configs.gene import structured_data_refresh_metadata as gene

    builder = _builder("gene")
    assert builder is gene.build_structured_data_metadata
    assert optional_kwargs(builder, session_id="s-1") == {}


def test_no_tenant_gives_none():
    assert _builder(None) is None
    assert _builder("") is None


def test_a_pack_without_the_point_gives_none_silently(monkeypatch, caplog):
    monkeypatch.setattr(
        agent_module, "client_pack_extensions", lambda tenant: ExtensionRegistry()
    )
    with caplog.at_level(logging.WARNING):
        assert _builder("clienta") is None
    assert not caplog.records


def test_a_tenant_that_is_not_a_client_warns_and_gives_none(caplog):
    with caplog.at_level(logging.WARNING):
        assert _builder("acme") is None
    assert "Failed importing tenant structured data builder" in caplog.text


@pytest.mark.parametrize("error", [ImportError("broken"), RuntimeError("boom")])
def test_a_builder_that_fails_to_load_warns_and_gives_none(monkeypatch, caplog, error):
    def broken():
        raise error

    registry = ExtensionRegistry()
    registry.register(StructuredDataRefresh, broken)
    monkeypatch.setattr(agent_module, "client_pack_extensions", lambda t: registry)
    with caplog.at_level(logging.WARNING):
        assert _builder("clienta") is None
    assert "Failed importing tenant structured data builder" in caplog.text


def test_old_lookup_also_warned_for_a_tenant_that_is_not_a_client(caplog):
    """The old by-path import of libs.tenant_configs.acme.* raised
    ModuleNotFoundError naming the missing package (not the module), so it
    logged a warning too; the new lookup keeps that."""
    import importlib

    with pytest.raises(ModuleNotFoundError) as exc:
        importlib.import_module(
            "libs.tenant_configs.acme.structured_data_refresh_metadata"
        )
    assert exc.value.name == "libs.tenant_configs.acme"
