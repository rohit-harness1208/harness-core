"""Architecture guards that import-linter cannot express: the domain and ports
use the standard library only; no env reads, no client names; the public
surface is small; and the design document records the decisions."""

import ast
import re
import sys
from pathlib import Path

import control_plane.agent.adaptive as adaptive_package
from control_plane.agent.adaptive.domain.capability import Capability
from control_plane.agent.tools.base import Need

ROOT = Path(adaptive_package.__file__).parent
OWN = "control_plane.agent.adaptive"
STDLIB = set(sys.stdlib_module_names)


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def test_the_domain_imports_only_the_standard_library_and_itself():
    files = sorted((ROOT / "domain").glob("*.py"))
    assert len(files) >= 8
    for path in files:
        for module in imports_of(path):
            top = module.split(".")[0]
            assert top in STDLIB or module.startswith(f"{OWN}.domain"), (
                path.name,
                module,
            )


def test_ports_and_the_pure_gate_rules_do_not_know_frameworks():
    allowed_third_party = set()
    for path in [
        ROOT / "ports.py",
        ROOT / "gate" / "rules.py",
        ROOT / "gate" / "static.py",
        ROOT / "outputs.py",
        ROOT / "design.py",
    ]:
        for module in imports_of(path):
            top = module.split(".")[0]
            assert (
                top in STDLIB or top in allowed_third_party or module.startswith(OWN)
            ), (path.name, module)


def test_only_the_loop_adapters_import_langchain():
    offenders = []
    for path in ROOT.rglob("*.py"):
        if any(
            m.split(".")[0] in {"langchain_core", "langgraph", "langchain"}
            for m in imports_of(path)
        ):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert sorted(offenders) == [
        "middleware.py",
        "prompt.py",
        "screening.py",
        "testing.py",
    ]


def test_no_environment_reads_and_no_client_names_in_core_code():
    sources = {p: p.read_text() for p in ROOT.rglob("*.py")}
    sources[ROOT.parent / "runtime" / "adaptive_wiring.py"] = (
        ROOT.parent / "runtime" / "adaptive_wiring.py"
    ).read_text()
    for path, text in sources.items():
        assert "os.environ" not in text and "getenv" not in text, path
        assert not re.search(r"\b(clienta|gene|clientb|sanofi)\b", text, re.I), path


def test_public_modules_have_no_wildcard_exports_beyond_all():
    for path in ROOT.rglob("*.py"):
        assert "import *" not in path.read_text().replace("'import *'", "").replace(
            '"import *"', ""
        ), path


def test_capabilities_are_documented_and_needs_are_real():
    from control_plane.agent.adaptive.gate.policy import ALLOWED_NEEDS

    design = (ROOT / "DESIGN.md").read_text()
    for capability in Capability:
        assert capability.value in design, capability
    assert ALLOWED_NEEDS <= {need.value for need in Need}
    assert "## Decisions" in design


def test_every_adaptive_module_has_a_docstring():
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text())
        assert ast.get_docstring(tree), path
