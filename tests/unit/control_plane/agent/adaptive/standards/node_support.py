"""Run the official JavaScript reference clients from tests (headless Node, no browser).

Two pinned package sets, installed on first use (``node_modules`` is git-ignored):

- ``node/``: ``@a2ui/web_core`` + ``@a2ui/react`` (+ jsdom), ``@ag-ui/client``;
- ``node_mcp/``: ``@modelcontextprotocol/ext-apps`` (the official MCP Apps View runtime)
  and the MCP v2 SDK it needs. Separate because it requires zod 4 and the A2UI renderer
  zod 3.

Tests that need them skip, with the reason, when Node/npm or the network is missing, so
the suite stays green offline; the standards run in CI/dev where they are present.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

import pytest

HERE = Path(__file__).parent
NODE_DIR = HERE / "node"
NODE_MCP_DIR = HERE / "node_mcp"
_state: dict[Path, Optional[str]] = {}
_MARKER = {
    NODE_DIR: ("@a2ui", "web_core"),
    NODE_MCP_DIR: ("@modelcontextprotocol", "ext-apps"),
}


def ensure_node(directory: Path = NODE_DIR) -> None:
    """Skip the calling test unless the pinned packages of ``directory`` are installed."""
    if directory not in _state:
        _state[directory] = _install(directory)
    if _state[directory]:
        pytest.skip(_state[directory])


def _install(directory: Path) -> Optional[str]:
    if shutil.which("node") is None or shutil.which("npm") is None:
        return "node/npm not available"
    scope, name = _MARKER[directory]
    if (directory / "node_modules" / scope / name).exists():
        return None
    done = subprocess.run(
        ["npm", "install", "--no-audit", "--no-fund"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if done.returncode != 0:
        return f"npm install failed: {done.stderr[-300:]}"
    return None


def run_node(
    script: str, payload: Any, timeout: int = 120, directory: Path = NODE_DIR
) -> dict[str, Any]:
    ensure_node(directory)
    done = subprocess.run(
        ["node", script],
        input=json.dumps(payload),
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)
