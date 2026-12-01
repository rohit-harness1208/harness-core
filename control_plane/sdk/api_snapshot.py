"""A snapshot of the public API of ``control_plane.sdk``: every exported name
with its signature (a class: its constructor and public methods).

The committed snapshot (``tests/unit/control_plane/sdk/sdk_api_snapshot.json``)
is what packs were written against. The test compares it with the code:

- a name removed or a signature changed is a breaking change: allowed only
  when ``SDK_VERSION``'s major is higher than the snapshot's;
- a name added needs the snapshot regenerated (and a minor bump), so additions
  are deliberate too.

Regenerate after a deliberate change::

    cd src && python -m control_plane.sdk.api_snapshot --write
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "unit"
    / "control_plane"
    / "sdk"
    / "sdk_api_snapshot.json"
)
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def _signature(obj: Any) -> str:
    try:
        text = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(...)"
    return _ADDRESS.sub("", text)


def _own_member(cls: type, name: str) -> bool:
    """Whether ``name`` is defined by this codebase (not pydantic, abc, ...)."""
    for base in cls.__mro__:
        if name in vars(base):
            return base.__module__.split(".")[0] in {"control_plane"}
    return False


def describe(obj: Any) -> dict[str, Any]:
    """The comparable shape of one exported name."""
    if inspect.isclass(obj):
        methods = {}
        for name, member in inspect.getmembers(obj):
            if name.startswith("_") or not _own_member(obj, name):
                continue
            if inspect.isfunction(member) or inspect.ismethod(member):
                methods[name] = _signature(member)
            elif isinstance(inspect.getattr_static(obj, name), property):
                methods[name] = "property"
        return {
            "kind": "class",
            "bases": [b.__name__ for b in obj.__bases__ if b is not object],
            "init": _signature(obj),
            "members": methods,
        }
    if callable(obj):
        return {"kind": "function", "signature": _signature(obj)}
    return {"kind": "value", "type": type(obj).__name__}


def snapshot() -> dict[str, Any]:
    import control_plane.sdk as sdk

    return {
        "sdk_version": sdk.SDK_VERSION,
        "api": {name: describe(getattr(sdk, name)) for name in sorted(sdk.__all__)},
    }


def compare(old: dict[str, Any], new: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(breaking changes, additions) going from ``old`` to ``new``."""
    breaking, added = [], []
    for name, shape in old["api"].items():
        if name not in new["api"]:
            breaking.append(f"{name}: removed from control_plane.sdk")
        elif new["api"][name] != shape:
            breaking.append(
                f"{name}: changed\n    was {shape}\n    now {new['api'][name]}"
            )
    added = sorted(set(new["api"]) - set(old["api"]))
    return breaking, added


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m control_plane.sdk.api_snapshot")
    parser.add_argument("--write", action="store_true", help="rewrite the snapshot")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    text = json.dumps(snapshot(), indent=1, sort_keys=True) + "\n"
    if args.write:
        args.path.write_text(text, encoding="utf-8")
        return 0
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
