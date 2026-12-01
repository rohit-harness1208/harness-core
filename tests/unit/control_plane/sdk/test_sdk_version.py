"""``SDK_VERSION``, version ranges, the startup compatibility check, ``deprecated``."""

import warnings

import pytest

from control_plane.tenancy.domain.sdk_version import (
    SDK_VERSION,
    SdkDeprecationWarning,
    SdkIncompatible,
    check_sdk_compat,
    deprecated,
    parse_version,
    sdk_supports,
)


def test_sdk_version_is_semver():
    assert len(SDK_VERSION.split(".")) == 3
    assert parse_version(SDK_VERSION) >= (1, 0, 0)


@pytest.mark.parametrize(
    "spec,version,expected",
    [
        (">=1.0,<2", "1.0.0", True),
        (">=1.0,<2", "1.9.3", True),
        (">=1.0,<2", "2.0.0", False),
        (">=1.2", "1.1.9", False),
        ("==1.*", "1.4.0", True),
        ("==1.*", "2.0.0", False),
        ("~=1.2", "1.9.0", True),
        ("~=1.2", "2.0.0", False),
        ("!=1.1.0,>=1", "1.1.0", False),
        (">1,<=1.5", "1.5.0", True),
    ],
)
def test_ranges(spec, version, expected):
    assert sdk_supports(spec, version) is expected


@pytest.mark.parametrize("bad", ["", "1.0", ">=one", ">=1.0 <2", "^1.0", ">=1.*"])
def test_a_malformed_range_names_the_fix(bad):
    with pytest.raises(SdkIncompatible, match=r">=1\.0,<2|not a version|needs =="):
        sdk_supports(bad, "1.0.0")


def test_startup_refuses_an_incompatible_core_and_says_what_to_do():
    with pytest.raises(SdkIncompatible) as error:
        check_sdk_compat(">=2,<3", pack="client 'acme'", version="1.4.0")
    message = str(error.value)
    assert "client 'acme'" in message and "1.4.0" in message and "sdk:" in message
    check_sdk_compat(None)  # undeclared passes (the check CLI warns)
    check_sdk_compat(">=1.0,<2", version="1.4.0")


def test_deprecated_function_warns_with_the_replacement():
    @deprecated("renamed", since="1.1.0", removed_in="2.0.0", replacement="new")
    def old(x):
        return x + 1

    with pytest.warns(SdkDeprecationWarning, match=r"Use new.*removed in sdk 2\.0\.0"):
        assert old(1) == 2


def test_deprecated_class_warns_on_construction():
    @deprecated("gone", since="1.1.0")
    class Old:
        def __init__(self, v):
            self.v = v

    with pytest.warns(SdkDeprecationWarning):
        assert Old(3).v == 3


def test_deprecated_rejects_a_bad_version():
    with pytest.raises(SdkIncompatible):
        deprecated("x", since="soon")


def test_undecorated_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sdk_supports(">=1", "1.0.0")
