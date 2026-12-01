"""The contract every client pack must meet (run through the conformance plugin).

Each test takes a ``pack`` (see ``plugin.py``) and fails with a message that
says what to change. ``python -m control_plane.clients.check <client>`` runs
the same checks outside pytest and reports them together.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import control_plane
from control_plane.sdk import pack_audit
from control_plane.sdk.conformance.plugin import PackUnderTest
from control_plane.sdk.pack_check import check_pack, locate
from control_plane.tenancy.domain.extensions import ExtensionRegistry
from control_plane.tenancy.domain.sdk_version import SDK_VERSION, sdk_supports
from control_plane.tenancy.services.client_config import (
    build_client_config,
    read_config_data,
)
from control_plane.tenancy.services.extensions import load_extensions
from control_plane.tenancy.services.packs import pack_location

CORE_ROOT = Path(control_plane.__file__).resolve().parent


def _location(pack: PackUnderTest):
    found = locate(pack.name, pack.path) if pack.path else pack_location(pack.name)
    assert found is not None, f"pack {pack.name!r} could not be located"
    return found


def test_the_pack_passes_the_check(pack: PackUnderTest):
    """Config, files, kernel, extensions, seeds, prompt and imports, all at once."""
    report = check_pack(pack.name, pack.path)
    assert report.ok, "\n" + report.text()


def test_config_is_valid_and_named_for_its_folder(pack: PackUnderTest):
    location = _location(pack)
    config = build_client_config(
        read_config_data(location.config_path),
        source=str(location.config_path),
        expected_name=location.name,
    )
    assert config.name == location.name
    assert config.name == location.directory.name or location.origin != "repo"


def test_pack_declares_an_sdk_range_this_core_satisfies(pack: PackUnderTest):
    location = _location(pack)
    config = build_client_config(
        read_config_data(location.config_path),
        source=str(location.config_path),
        expected_name=location.name,
    )
    if config.sdk is None:
        pytest.skip("legacy pack: no `sdk:` declared (new packs must declare one)")
    assert sdk_supports(config.sdk), (
        f"pack wants sdk {config.sdk!r}, this core is {SDK_VERSION}"
    )


def test_extensions_register_without_duplicates(pack: PackUnderTest):
    location = _location(pack)
    registry = load_extensions(location.name)
    points = registry.points()
    assert all(isinstance(point, type) for point in points), (
        "register(point, factory): point must be a class"
    )
    assert all(callable(factory) for factory in points.values())
    # registering is deterministic: a second, fresh registry gets the same points
    again = ExtensionRegistry()
    module = (
        __import__(f"{location.package}.extensions", fromlist=["register"])
        if ((location.directory / "extensions.py").is_file())
        else None
    )
    if module is not None:
        module.register(again)
        assert set(again.points()) <= set(points)


def test_starter_tools_pass_the_gate(pack: PackUnderTest):
    report = check_pack(pack.name, pack.path)
    rejected = [f for f in report.errors if f.where.startswith("seeds")]
    assert not rejected, "\n".join(str(f) for f in rejected)


def test_the_chat_prompt_renders(pack: PackUnderTest):
    report = check_pack(pack.name, pack.path)
    failed = [f for f in report.findings if f.where.startswith("prompts")]
    assert not failed, "\n".join(str(f) for f in failed)


def test_pack_imports_only_the_sdk(pack: PackUnderTest):
    location = _location(pack)
    violations = pack_audit.import_violations(
        location.directory, location.package, client=pack.name
    )
    assert not violations, "\n".join(str(v) for v in violations)


def test_core_never_names_the_client(pack: PackUnderTest):
    if pack.name in pack_audit.names_policed_elsewhere():
        pytest.skip("covered by tests/unit/architecture (known-strings allow-list)")
    location = _location(pack)
    config = build_client_config(
        read_config_data(location.config_path), expected_name=location.name
    )
    hits = pack_audit.client_name_hits(CORE_ROOT, [config.name, *config.aliases])
    assert not hits, "core code names this client:\n" + "\n".join(str(h) for h in hits)
