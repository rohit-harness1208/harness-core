"""pytest plugin for the conformance suite: the ``--pack`` option and discovery.

Load it with ``-p control_plane.sdk.conformance.plugin`` (or from a conftest by
importing ``pytest_addoption`` and ``pytest_generate_tests``). Any test with a
``pack`` argument runs once per pack found.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from control_plane.config.process_env import set_env_defaults

# The sdk reads settings at import; the suite needs none of a deployment's.
set_env_defaults(ENVIRONMENT="conformance", TENANT_NAME="conformance")

from control_plane.tenancy.services.client_config import (  # noqa: E402
    read_config_data,
)
from control_plane.tenancy.services.packs import (  # noqa: E402
    CLIENTS_DIR,
    PackLocation,
    entry_point_packs,
    pack_location,
    repo_packs,
)


@dataclass(frozen=True)
class PackUnderTest:
    """One pack the suite runs against."""

    name: str
    #: folder to register when the pack is not already known to the loaders
    path: Path | None
    location: PackLocation | None = None

    def __str__(self) -> str:
        return self.name


def pytest_addoption(parser: Any) -> None:
    parser.addoption(
        "--pack",
        action="append",
        default=[],
        metavar="NAME_OR_PATH",
        help="a client pack to check: a folder, an installed pack, or a name "
        "under clients/ (repeatable; default: every pack under clients/)",
    )


def resolve(spec: str) -> PackUnderTest:
    """A ``--pack`` value as a pack: a folder with config.yaml, else a known name."""
    path = Path(spec)
    if path.is_dir() and (path / "config.yaml").is_file():
        data = read_config_data(path / "config.yaml")
        name = data.get("name") if isinstance(data, dict) else None
        return PackUnderTest(str(name or path.resolve().name), path.resolve())
    location = pack_location(spec)
    if location is None:
        raise ValueError(
            f"--pack {spec!r}: not a folder with a config.yaml and not a known "
            "pack (a folder of clients/ or an installed `control_plane.client_packs` "
            "entry point)"
        )
    return PackUnderTest(spec, None, location)


def discover(specs: list[str]) -> list[PackUnderTest]:
    """The packs to test: ``specs`` if given, else every pack under ``clients/``
    plus installed ones."""
    if specs:
        return [resolve(spec) for spec in specs]
    found = {**entry_point_packs(), **repo_packs(CLIENTS_DIR)}
    return [PackUnderTest(name, None, loc) for name, loc in sorted(found.items())]


def pytest_generate_tests(metafunc: Any) -> None:
    if "pack" in metafunc.fixturenames:
        packs = discover(list(metafunc.config.getoption("--pack", default=[])))
        metafunc.parametrize("pack", packs, ids=[p.name for p in packs])
