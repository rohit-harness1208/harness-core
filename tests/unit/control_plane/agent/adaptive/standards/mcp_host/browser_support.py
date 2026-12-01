"""Run ``drive.mjs`` (real headless Chromium) against a ``HostHarness``.

Serialised through the shared ``browser-lock.sh`` when it exists (other engineers use
browsers on the same machine); skips, with the reason, without Node/network/Chromium.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from node_support import NODE_MCP_DIR, ensure_node

LOCK = Path(
    os.environ.get(
        "HARNESS_BROWSER_LOCK",
        "/path/to/workspace/harness-next/scripts/browser-lock.sh",
    )
)


def _chromium() -> bool:
    if os.environ.get("CHROMIUM_PATH"):
        return True
    root = Path.home() / "Library/Caches/ms-playwright"
    return any(root.glob("chromium_headless_shell-*/*/chrome-headless-shell")) or any(
        (Path.home() / ".cache/ms-playwright").glob(
            "chromium_headless_shell-*/*/headless_shell"
        )
    )


def require_browser() -> None:
    ensure_node(NODE_MCP_DIR)
    if shutil.which("node") is None:
        pytest.skip("node not available")
    if not (NODE_MCP_DIR / "node_modules" / "playwright-core").exists():
        pytest.skip("playwright-core not installed in node_mcp")
    if not _chromium():
        pytest.skip("no cached headless Chromium (set CHROMIUM_PATH)")


def _wait_for_load(limit: float = 11.0, tries: int = 6) -> None:
    for _ in range(tries):
        if os.getloadavg()[0] < limit:
            return
        time.sleep(10)


def drive(harness: Any, steps: list[dict[str, Any]], timeout: int = 150) -> dict:
    require_browser()
    _wait_for_load()
    command = ["node", "drive.mjs"]
    if LOCK.exists():
        command = [str(LOCK), *command]
    done = subprocess.run(
        command,
        input=json.dumps({"hostUrl": harness.host_origin + "/", "steps": steps}),
        cwd=NODE_MCP_DIR,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)
