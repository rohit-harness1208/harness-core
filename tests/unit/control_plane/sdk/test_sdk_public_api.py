"""The public API of ``control_plane.sdk`` cannot change by accident.

Packs are written against the committed snapshot of every exported name and
signature. A removed name or changed signature fails here unless the SDK's
major version went up; an added name needs the snapshot regenerated:
``cd src && python -m control_plane.sdk.api_snapshot --write``.
"""

import inspect
import json

import pytest

import control_plane.sdk as sdk
from control_plane.sdk import api_snapshot
from control_plane.tenancy.domain.sdk_version import parse_version

REGENERATE = (
    "If this is deliberate: breaking changes need a new SDK major (SDK_VERSION in "
    "control_plane/tenancy/domain/sdk_version.py) after a deprecation period; "
    "additions need a minor bump. Then run "
    "`cd src && python -m control_plane.sdk.api_snapshot --write`."
)

# Exported classes and functions that have no docstring yet. Shrink-only: add a
# docstring and remove the name here; a NEW export must come documented.
UNDOCUMENTED = {
    "UserLookupService",
    "get_tenant_id_by_name",
    "Conversations",
    "EventBus",
    "FeatureExtractionRepository",
    "NotificationEnqueue",
    "AccessService",
}


@pytest.fixture(scope="module")
def committed():
    return json.loads(api_snapshot.DEFAULT_PATH.read_text(encoding="utf-8"))


def test_no_breaking_change_without_a_major_bump(committed):
    breaking, _ = api_snapshot.compare(committed, api_snapshot.snapshot())
    major_now = parse_version(sdk.SDK_VERSION)[0]
    major_then = parse_version(committed["sdk_version"])[0]
    if major_now > major_then:
        return
    assert not breaking, (
        "Breaking change to control_plane.sdk:\n"
        + "\n".join(breaking)
        + "\n"
        + REGENERATE
    )


def test_the_snapshot_is_current(committed):
    current = api_snapshot.snapshot()
    _, added = api_snapshot.compare(committed, current)
    assert not added, f"New sdk exports {added} are not in the snapshot. {REGENERATE}"
    assert committed["sdk_version"] == current["sdk_version"], (
        "SDK_VERSION changed without regenerating the snapshot. " + REGENERATE
    )


def test_all_is_complete_and_unique():
    assert len(sdk.__all__) == len(set(sdk.__all__)), "duplicate names in __all__"
    missing = [n for n in sdk.__all__ if not hasattr(sdk, n)]
    assert not missing, f"in __all__ but not defined: {missing}"
    public = {
        n
        for n, v in vars(sdk).items()
        if not n.startswith("_") and not inspect.ismodule(v)
    }
    assert not public - set(sdk.__all__), (
        "imported into sdk but not in __all__ (so not public): "
        f"{sorted(public - set(sdk.__all__))}"
    )


def test_every_export_is_documented():
    undocumented = {
        n
        for n in sdk.__all__
        if (inspect.isclass(getattr(sdk, n)) or inspect.isfunction(getattr(sdk, n)))
        and not inspect.getdoc(getattr(sdk, n))
    }
    assert undocumented <= UNDOCUMENTED, (
        f"add a docstring to: {sorted(undocumented - UNDOCUMENTED)}"
    )
    assert not (UNDOCUMENTED - undocumented), (
        "now documented, remove from UNDOCUMENTED: "
        f"{sorted(UNDOCUMENTED - undocumented)}"
    )


def test_the_surface_a_pack_needs_is_exported():
    needed = {
        # config-first packs
        "ClientConfig", "AdaptiveConfig", "DesignSystemConfig", "UsersConfig",
        # seed catalog and design system
        "SeedCatalog", "FileSeedCatalog", "DesignSystem",
        # extension points
        "ExtensionRegistry", "ToolProvider", "UserDirectory", "BasePromptProvider",
        "VoiceAgentConfig", "CrmV2Pack", "SessionWorkflow",
        # ports for custom adapters
        "ToolStore", "Approver", "ToolExecutor", "Sandbox", "Clock", "IdGen",
        # events
        "EventBus", "ToolEvent", "ToolCall", "ToolResult", "ToolVersionEvent",
        # versioning
        "SDK_VERSION", "check_sdk_compat", "deprecated",
    }  # fmt: skip
    assert not needed - set(sdk.__all__), sorted(needed - set(sdk.__all__))


def test_test_helpers_are_exported_with_their_own_all():
    from control_plane.sdk import testing

    for name in ("use_pack", "run_scripted_turn", "ScriptedModel", "FakeSandbox"):
        assert name in testing.__all__
