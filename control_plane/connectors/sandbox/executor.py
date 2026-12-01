"""Run model-written Python in the sandbox executor service (our
``python_sandbox`` app): the default ``Sandbox`` plug.

Copied from ``libs/workflow/tools/python_executor.py``
(``run_python_with_sandbox`` and the helpers it uses; the generic
``python_executor`` tool and the local-subprocess runner are not copied: only
a client's own executor tool calls these). Changes:

- ``get_summary`` (the code caption, an LLM call) lives with the agent's tools
  (``control_plane.agent.tools.code_summary``).
- ``ExecutorSandbox`` is the ``Sandbox`` plug whose ``run`` is
  ``run_python_with_sandbox``; the agent kernel picks it (``sandbox:
  executor``, the default).
- Docstrings name no client.
- The sandbox URL is ``orchestration.sandbox_executor_url`` from settings
  (``SANDBOX_EXECUTOR_URL``, same default), read when called instead of at
  import.
"""

import base64
import io
import logging
import tarfile
from pathlib import Path
from typing import Optional

import httpx

from control_plane.config import get_settings
from control_plane.connectors.sandbox.base import Sandbox

logger = logging.getLogger(__name__)


def get_secure_data_path(user_workdir: Optional[str] = None) -> str:
    """
    Get the local data directory path on the host machine.
    This is where we READ files from to send to the sandbox.
    """
    # Resolve relative workdir against CWD first — sync_user_data() stores
    # files relative to CWD, so this works in both local dev and Docker.
    if user_workdir and not Path(user_workdir).is_absolute():
        cwd_based = Path.cwd() / user_workdir
        if cwd_based.exists() and cwd_based.is_dir():
            return str(cwd_based.resolve())

    current_dir = Path(__file__).resolve().parent
    search_dir = current_dir
    base_data_path = None

    # Locate the src/data directory by traversing up
    while search_dir.parent != search_dir:
        if (search_dir / "src").exists() and not search_dir.name == "src":
            base_data_path = search_dir / "src" / "data"
            break
        search_dir = search_dir.parent

    if not base_data_path:
        base_data_path = Path.cwd() / "data"

    if user_workdir:
        user_path = Path(user_workdir)
        if not user_path.is_absolute():
            clean_user_workdir = user_workdir.lstrip("./")
            if clean_user_workdir.startswith("data/"):
                clean_user_workdir = clean_user_workdir[5:]

            full_user_path = base_data_path / clean_user_workdir
            if full_user_path.exists():
                return str(full_user_path.resolve())
        else:
            try:
                user_path.resolve().relative_to(base_data_path.resolve())
                if user_path.exists():
                    return str(user_path.resolve())
            except ValueError:
                print(
                    "[DEBUG] User workdir outside data directory, ignoring for security"
                )

    base_data_path.mkdir(parents=True, exist_ok=True)
    return str(base_data_path.resolve())


def create_data_tar(data_path: str) -> Optional[str]:
    """
    Create a base64-encoded gzipped tar archive of the data directory.
    Returns None if the directory doesn't exist or is empty.
    """
    data_dir = Path(data_path)
    if not data_dir.exists() or not data_dir.is_dir():
        return None

    # Check if directory has any contents
    contents = list(data_dir.iterdir())
    if not contents:
        return None

    try:
        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
            for item in contents:
                tar.add(str(item), arcname=item.name)

        tar_bytes = tar_buffer.getvalue()
        return base64.b64encode(tar_bytes).decode("utf-8")
    except Exception as e:
        print(f"[WARNING] Failed to create data tar: {e}")
        return None


def _auth_headers() -> dict[str, str]:
    """``X-Sandbox-Token`` when ``SANDBOX_SHARED_SECRET`` is set (the service
    checks it once its auth mode is switched on; until then it ignores it)."""
    secret = get_settings().orchestration.sandbox_shared_secret
    return {"X-Sandbox-Token": secret.get_secret_value()} if secret else {}


async def run_python_with_sandbox(
    code: str,
    workdir: Optional[str] = None,
    timeout: float = 15.0,
    data_tar_base64: Optional[str] = None,
) -> tuple[int, str]:
    """
    Run Python code by sending it to the remote sandbox executor service.
    Data is packaged as a tar archive and sent with the request.

    If `data_tar_base64` is provided, it is sent as-is — callers that build
    the tar in memory (e.g. a client pulling rep data from Postgres) bypass the
    disk-based `workdir` path entirely.
    """
    if data_tar_base64 is None:
        host_data_path = get_secure_data_path(workdir)
        data_tar_base64 = create_data_tar(host_data_path)

    # Prepare request payload
    payload = {
        "code": code,
        "timeout": timeout,
    }
    if data_tar_base64:
        payload["data_tar_base64"] = data_tar_base64

    # HTTP timeout includes buffer for network overhead
    http_timeout = timeout + 30.0
    sandbox_executor_url = get_settings().orchestration.sandbox_executor_url

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(http_timeout)) as client:
            response = await client.post(
                f"{sandbox_executor_url}/execute",
                json=payload,
                headers=_auth_headers(),
            )
            response.raise_for_status()

            result = response.json()
            exit_code = result.get("exit_code", 1)
            output = result.get("output", "")
            error = result.get("error")

            if error and exit_code != 0:
                return exit_code, error
            return exit_code, output or "Code executed successfully (no output)"

    except httpx.TimeoutException:
        return (
            1,
            f"Execution timed out after {http_timeout} seconds (code timeout: {timeout}s + 30s network buffer)",  # noqa: E501
        )
    except httpx.HTTPStatusError as e:
        return 1, f"Sandbox service error: {e.response.status_code} - {e.response.text}"
    except httpx.ConnectError:
        return 1, "Failed to connect to sandbox executor service"
    except Exception as e:
        return 1, f"System Error: {e}"


class ExecutorSandbox(Sandbox):
    """Our sandbox executor service (``SANDBOX_EXECUTOR_URL``)."""

    name = "executor"

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        return await run_python_with_sandbox(
            code, workdir=workdir, timeout=timeout, data_tar_base64=data_tar_base64
        )


__all__ = [
    "ExecutorSandbox",
    "create_data_tar",
    "get_secure_data_path",
    "run_python_with_sandbox",
]
