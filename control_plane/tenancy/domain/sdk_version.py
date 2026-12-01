"""The SDK's version, version ranges, and the deprecation helper.

``control_plane.sdk`` is the one surface a client pack imports, so it has a
version a pack can depend on. ``SDK_VERSION`` follows semver:

- patch: fixes, nothing a pack can notice;
- minor: names added to ``control_plane.sdk`` (a pack written for 1.2 may need
  1.2; one written for 1.0 still works on 1.2);
- major: a name removed or a signature changed incompatibly. Before that, the
  name is marked with ``deprecated`` for at least one minor release.

A pack states what it was written for in its ``config.yaml``
(``sdk: ">=1.0,<2"``) and startup refuses a core outside that range, with the
fix in the message. A public-API snapshot test fails on an accidental
breaking change (``tests/unit/control_plane/sdk``): changing the snapshot is
the deliberate act that goes with a version bump.

Pure Python (standard library only), so config validation can use it. The
range syntax is the common subset of PEP 440 / npm: comma-separated clauses of
``>=  >  <=  <  ==  !=  ~=`` and a version of one to three numbers
(``">=1.0,<2"``, ``"~=1.2"``, ``"==1.*"``).
"""

from __future__ import annotations

import functools
import re
import warnings
from collections.abc import Callable
from typing import Any, TypeVar

#: The version of the pack-facing API (``control_plane.sdk``). Bump it with the
#: public-API snapshot (see the module docstring).
SDK_VERSION = "1.12.0"

Version = tuple[int, int, int]

_CLAUSE = re.compile(r"^(>=|<=|==|!=|~=|>|<)\s*(\d+(?:\.(?:\d+|\*)){0,2})$")
_FN = TypeVar("_FN", bound=Callable[..., Any])


class SdkIncompatible(ValueError):
    """A pack asks for an SDK version this core does not provide."""


class SdkDeprecationWarning(DeprecationWarning):
    """A name of ``control_plane.sdk`` that will be removed in a later major."""


def parse_version(text: str) -> Version:
    """``"1.2.3"`` (or ``"1.2"``, ``"1"``) as ``(1, 2, 3)``."""
    parts = str(text).strip().split(".")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise SdkIncompatible(
            f"{text!r} is not a version; write it like 1.0.0 (major.minor.patch)"
        )
    numbers = [int(p) for p in parts] + [0] * (3 - len(parts))
    return (numbers[0], numbers[1], numbers[2])


def _clauses(spec: str) -> list[tuple[str, str]]:
    found = []
    for raw in str(spec).split(","):
        clause = raw.strip()
        match = _CLAUSE.match(clause)
        if not match:
            raise SdkIncompatible(
                f"{clause!r} is not a version clause in sdk: {spec!r}; "
                'write something like ">=1.0,<2"'
            )
        found.append((match.group(1), match.group(2)))
    return found


def validate_specifier(spec: str) -> str:
    """``spec`` itself when it parses; ``SdkIncompatible`` (naming the fix) when not."""
    _clauses(spec)
    return spec


def sdk_supports(spec: str, version: str = SDK_VERSION) -> bool:
    """Whether ``version`` (default: this core's) satisfies the range ``spec``."""
    have = parse_version(version)
    for op, wanted in _clauses(spec):
        if not _holds(op, wanted, have):
            return False
    return True


def _holds(op: str, wanted: str, have: Version) -> bool:
    if wanted.endswith(".*"):  # ==1.* / !=1.2.*: match the given prefix
        prefix = tuple(int(p) for p in wanted[:-2].split("."))
        same = have[: len(prefix)] == prefix
        if op == "==":
            return same
        if op == "!=":
            return not same
        raise SdkIncompatible(f"a .* version needs == or !=, not {op!r}: {wanted!r}")
    target = parse_version(wanted)
    if op == "~=":  # compatible release: >=target, same leading numbers
        width = max(len(wanted.split(".")) - 1, 1)
        return have >= target and have[:width] == target[:width]
    return {
        ">=": have >= target,
        ">": have > target,
        "<=": have <= target,
        "<": have < target,
        "==": have == target,
        "!=": have != target,
    }[op]


def check_sdk_compat(
    spec: str | None, *, pack: str = "the pack", version: str = SDK_VERSION
) -> None:
    """Raise ``SdkIncompatible`` unless ``version`` satisfies ``spec``.

    ``spec`` is the pack's ``sdk:`` value; ``None`` (not declared) passes, and
    ``python -m control_plane.clients.check`` warns about it.
    """
    if spec is None:
        return
    if not sdk_supports(spec, version):
        raise SdkIncompatible(
            f"{pack} was written for sdk {spec!r} but this core provides sdk "
            f"{version}. Either run the pack on a core in that range, or port the "
            "pack to this sdk (see the deprecation warnings it raises) and change "
            f"`sdk:` in its config.yaml to a range that includes {version}."
        )


def deprecated(
    reason: str,
    *,
    since: str,
    removed_in: str | None = None,
    replacement: str | None = None,
) -> Callable[[_FN], _FN]:
    """Mark a function or class of ``control_plane.sdk`` as going away.

    Calling it warns (``SdkDeprecationWarning``, shown by default) with what to
    use instead. Keep a deprecated name for at least one minor release before
    removing it in the next major, and say so in ``removed_in``::

        @deprecated("use new_name", since="1.3.0", removed_in="2.0.0",
                    replacement="new_name")
        def old_name(...): ...
    """
    parse_version(since)
    if removed_in is not None:
        parse_version(removed_in)

    def decorate(target: _FN) -> _FN:
        label = getattr(target, "__qualname__", repr(target))
        message = f"{label} is deprecated since sdk {since}: {reason}"
        if replacement:
            message += f" Use {replacement}."
        if removed_in:
            message += f" It will be removed in sdk {removed_in}."
        if isinstance(target, type):
            original_init = target.__init__

            @functools.wraps(original_init)
            def init(self: Any, *args: Any, **kwargs: Any) -> None:
                warnings.warn(message, SdkDeprecationWarning, stacklevel=2)
                original_init(self, *args, **kwargs)

            target.__init__ = init  # type: ignore[method-assign]
            target.__deprecated_since__ = since  # type: ignore[attr-defined]
            return target  # type: ignore[return-value]

        @functools.wraps(target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            warnings.warn(message, SdkDeprecationWarning, stacklevel=2)
            return target(*args, **kwargs)

        wrapper.__deprecated_since__ = since  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorate


__all__ = [
    "SDK_VERSION",
    "SdkDeprecationWarning",
    "SdkIncompatible",
    "check_sdk_compat",
    "deprecated",
    "parse_version",
    "sdk_supports",
    "validate_specifier",
]
