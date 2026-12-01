"""Static checks of a pack's source: what it imports, and what core names.

Two rules keep a pack deliverable on its own and core free of any one client:

1. A pack imports only ``control_plane.sdk`` (plus the standard library, third
   party libraries and its own modules): not the rest of ``control_plane``, not
   ``libs`` or the old app packages, not another pack. import-linter enforces
   this for packs in this repo (``src/pyproject.toml``); this audit enforces it
   for a pack kept anywhere, and also catches a module path written as a string
   (``import_module("libs....")``) that import-linter cannot see.
2. Core code (everything outside ``clients/``) never names a client.

``clients/legacy_imports.json`` is the shrinking list of packs not moved yet, mirroring the
``ignore_imports`` of that contract. A pack outside this repo gets no leniency.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

#: The old app packages and shared libs a pack must not reach (mirrors the
#: import-linter contract "client packs import only the sdk").
OLD_PACKAGES = frozenset(
    {
        "libs", "admin", "alerts", "analytics", "authentication", "crm_overview",
        "dictation", "feature_access", "feature_extract_admin", "feedback",
        "hcp_directory", "integrations", "notification", "partner_api",
        "processors", "proxy", "python_sandbox", "rep_dashboard", "scheduler",
        "session", "smart_routing", "storage_browser", "target_lists", "tenant",
        "user_preferences", "vapi", "workflow",
    }
)  # fmt: skip

SDK = "control_plane.sdk"

LEGACY_FILE = Path(__file__).resolve().parents[1] / "clients" / "legacy_imports.json"


def _legacy() -> dict:
    return json.loads(LEGACY_FILE.read_text(encoding="utf-8"))


def legacy_imports() -> dict[str, dict[str, tuple[str, ...]]]:
    """pack -> {file: prefixes it may still import}: the packs not moved onto the
    sdk yet (``clients/legacy_imports.json``; entries only ever go away)."""
    return {
        pack: {f: tuple(prefixes) for f, prefixes in files.items()}
        for pack, files in _legacy()["imports"].items()
    }


def names_policed_elsewhere() -> frozenset[str]:
    """Packs whose names in core the architecture test polices with its own
    known-strings allow-list."""
    return frozenset(_legacy()["names_policed_elsewhere"])


@dataclass(frozen=True)
class Violation:
    file: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line} {self.message}"


def _python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _imported(tree: ast.AST, module: str, is_init: bool):
    """(line, absolute module name) for every import; relative ones resolved."""
    package = module if is_init else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            yield node.lineno, target
            for alias in node.names:
                yield node.lineno, f"{target}.{alias.name}"


def _allowed(target: str, own: str, allowed: tuple[str, ...]) -> bool:
    if target == own or target.startswith(own + "."):
        return True
    if target == SDK or target.startswith(SDK + "."):
        return True
    return any(target == a or target.startswith(a + ".") for a in allowed)


def import_violations(
    directory: Path, package: str, *, client: str | None = None
) -> list[Violation]:
    """Imports in the pack at ``directory`` (importable as ``package``) that
    go anywhere in this codebase but the sdk, the pack itself, or its legacy
    allowance."""
    legacy = legacy_imports().get(client or "", {})
    found: list[Violation] = []
    for path in _python_files(directory):
        rel = path.relative_to(directory)
        module = ".".join([package, *rel.with_suffix("").parts])
        if rel.name == "__init__.py":
            module = module.removesuffix(".__init__")
        allowed = legacy.get(rel.as_posix(), ())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, target in _imported(tree, module, rel.name == "__init__.py"):
            top = target.split(".")[0]
            if _allowed(target, package, allowed):
                continue
            if target.startswith("control_plane") or top in OLD_PACKAGES:
                found.append(
                    Violation(
                        rel.as_posix(),
                        line,
                        f"imports {target}; a pack imports only control_plane.sdk "
                        "(ask for the name to be exported there instead)",
                    )
                )
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.match(r"^(libs|control_plane\.(?!sdk\b))[\w.]+$", node.value)
                and not _allowed(node.value, package, allowed)
                and node.value.split(".")[0] not in {package.split(".")[0]}
            ):
                found.append(
                    Violation(
                        rel.as_posix(),
                        node.lineno,
                        f"names module {node.value!r} in a string; same rule as an import",
                    )
                )
    return found


def client_name_hits(core_root: Path, names: list[str]) -> list[Violation]:
    """Core string constants (outside ``clients/``) that name one of ``names``
    as a whole word, any case. Docstrings are documentation, not behaviour, and
    are skipped; every other string counts."""
    if not names:
        return []
    pattern = re.compile(
        r"(?<![a-z0-9_])(" + "|".join(re.escape(n) for n in names) + r")(?![a-z0-9_])",
        re.IGNORECASE,
    )
    hits = []
    for path in _python_files(core_root):
        rel = path.relative_to(core_root)
        if rel.parts[0] == "clients":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        documentation = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in documentation
            ):
                match = pattern.search(node.value)
                if match:
                    hits.append(
                        Violation(
                            rel.as_posix(),
                            node.lineno,
                            f"core names client {match.group(0)!r}",
                        )
                    )
    return hits


__all__ = [
    "legacy_imports",
    "names_policed_elsewhere",
    "OLD_PACKAGES",
    "Violation",
    "client_name_hits",
    "import_violations",
]
