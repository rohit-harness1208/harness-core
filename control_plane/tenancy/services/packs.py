"""Where client packs live: this repo's ``clients/`` folder, packs registered in
process, and installed packages that declare the ``control_plane.client_packs``
entry point.

A delivery repo keeps a pack outside this repo as a normal Python package
(``acme_pack/`` with ``config.yaml``, optional ``extensions.py``, ``worker.py``,
``api.py``) and declares in its ``pyproject.toml``::

    [project.entry-points."control_plane.client_packs"]
    acme = "acme_pack"

The entry point name is the client name (``TENANT_NAME``), the value the
package. A pack in ``clients/`` wins over an entry point of the same name
(``python -m control_plane.clients.check`` reports the clash).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

CLIENTS_DIR = Path(__file__).resolve().parents[2] / "clients"
CONFIG_FILE = "config.yaml"
ENTRY_POINT_GROUP = "control_plane.client_packs"
REPO_PACKAGE = "control_plane.clients"


@dataclass(frozen=True)
class PackLocation:
    """One pack: its client name, importable package, folder and where it came from."""

    name: str
    package: str
    directory: Path
    origin: str  # "repo" | "entry_point" | "registered"

    @property
    def config_path(self) -> Path:
        return self.directory / CONFIG_FILE


_REGISTERED: dict[str, PackLocation] = {}


def register_pack(name: str, package: str, directory: Path) -> PackLocation:
    """Make a pack outside ``clients/`` known in this process (tests, ``--pack``)."""
    location = PackLocation(name, package, Path(directory), "registered")
    _REGISTERED[name] = location
    return location


def unregister_pack(name: str) -> None:
    _REGISTERED.pop(name, None)


def repo_packs(clients_dir: Path = CLIENTS_DIR) -> dict[str, PackLocation]:
    """Folders of ``clients_dir`` with a config.yaml (names starting ``_`` are
    templates and tooling, not clients)."""
    found = {}
    for config in sorted(clients_dir.glob(f"*/{CONFIG_FILE}")):
        name = config.parent.name
        if not name.startswith("_"):
            package = f"{REPO_PACKAGE}.{name}" if clients_dir == CLIENTS_DIR else name
            found[name] = PackLocation(name, package, config.parent, "repo")
    return found


def entry_point_packs() -> dict[str, PackLocation]:
    """Installed packages that declare the ``control_plane.client_packs`` entry point."""
    found = {}
    for point in entry_points(group=ENTRY_POINT_GROUP):
        try:
            spec = find_spec(point.value)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.submodule_search_locations:
            continue
        directory = Path(next(iter(spec.submodule_search_locations)))
        found[point.name] = PackLocation(
            point.name, point.value, directory, "entry_point"
        )
    return found


def pack_locations(clients_dir: Path = CLIENTS_DIR) -> dict[str, PackLocation]:
    """Every known pack by client name. Repo packs win over registered ones,
    which win over entry points. A custom ``clients_dir`` (tests) sees only itself."""
    found = repo_packs(clients_dir)
    if clients_dir != CLIENTS_DIR:
        return found
    for source in (_REGISTERED, entry_point_packs()):
        for name, location in source.items():
            found.setdefault(name, location)
    return found


def pack_location(name: str, clients_dir: Path = CLIENTS_DIR) -> PackLocation | None:
    """The pack named ``name`` (exactly), or None."""
    return pack_locations(clients_dir).get(name)


def pack_module(client: str, module: str) -> ModuleType | None:
    """``<pack package>.<module>`` (``extensions``, ``worker``, ``api``), or None
    when the pack has no such module. A module that fails to import for another
    reason raises, so a broken pack fails loudly."""
    location = pack_location(client)
    package = location.package if location else f"{REPO_PACKAGE}.{client}"
    full = f"{package}.{module}"
    try:
        return import_module(full)
    except ModuleNotFoundError as exc:
        if exc.name not in (full, package):
            raise
        return None
