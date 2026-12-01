"""Isolated runners for PURE tools (the fix of review finding F-14).

A pure tool is model-written Python with no declared needs. It used to run in
the shared executor service, whose child containers receive ``DATABASE_*`` and
have network, so any harness escape reached the database. These runners give it
its own container instead: no network, read-only root, non-root, no
capabilities, resource limits, and an environment holding only what the tool
declared (nothing by default). The flags are the draft sandbox's, from
``libs.sandbox_isolation``.

- ``DockerIsolatedSandbox``: ``docker run`` on this host (dev, or a host with a
  docker daemon).
- ``ServiceIsolatedSandbox``: asks the ``python_sandbox`` service's
  ``/execute_isolated`` endpoint, which runs the same container there (the
  backend task has no docker; the service does). It sends the shared secret.

Both answer ``(exit code, output)`` and never raise for a failed run.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx
from libs.sandbox_isolation.runner import (
    DEFAULT_IMAGE,
    IsolationProfile,
    run_script_isolated,
)

from control_plane.config import get_settings
from control_plane.connectors.sandbox.base import Sandbox

logger = logging.getLogger(__name__)
AUTH_HEADER = "X-Sandbox-Token"


def sandbox_auth_headers() -> dict[str, str]:
    """The shared-secret header for the executor service (empty if unset)."""
    secret = get_settings().orchestration.sandbox_shared_secret
    return {AUTH_HEADER: secret.get_secret_value()} if secret else {}


class DockerIsolatedSandbox(Sandbox):
    name = "isolated_docker"

    def __init__(
        self,
        *,
        image: str = DEFAULT_IMAGE,
        profile: IsolationProfile = IsolationProfile(),
        docker: str = "docker",
    ) -> None:
        self.image = image
        self.profile = profile
        self.docker = docker

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        # An isolated pure run has no data directory by design.
        return await run_script_isolated(
            code,
            image=self.image,
            timeout=timeout,
            profile=self.profile,
            docker=self.docker,
        )


class ServiceIsolatedSandbox(Sandbox):
    name = "isolated_service"

    def __init__(self, url: Optional[str] = None) -> None:
        self._url = url

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        url = self._url or get_settings().orchestration.sandbox_executor_url
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout + 30.0)
            ) as client:
                response = await client.post(
                    f"{url}/execute_isolated",
                    json={"code": code, "timeout": timeout},
                    headers=sandbox_auth_headers(),
                )
                response.raise_for_status()
                body = response.json()
        except httpx.TimeoutException:
            return 1, f"Execution timed out after {timeout:g} seconds"
        except httpx.ConnectError:
            return 1, "Failed to connect to sandbox executor service"
        except httpx.HTTPStatusError as error:
            # 404: the service predates /execute_isolated; 401: wrong secret.
            return 1, f"Sandbox service error: {error.response.status_code}"
        except Exception as error:  # fail closed, never run elsewhere
            return 1, f"System Error: {type(error).__name__}"
        exit_code = int(body.get("exit_code", 1))
        output = body.get("output", "") or ""
        return exit_code, output or "Code executed successfully (no output)"


def pure_runner_from_settings() -> Sandbox:
    """The ``Sandbox`` adaptive pure tools run in (``ADAPTIVE_PURE_RUNNER``)."""
    cfg = get_settings().orchestration
    kind = cfg.adaptive_pure_runner.strip().lower()
    if kind == "isolated_docker":
        return DockerIsolatedSandbox(image=cfg.adaptive_pure_image)
    if kind == "isolated_service":
        return ServiceIsolatedSandbox()
    if kind == "executor":
        from control_plane.connectors.sandbox.executor import ExecutorSandbox

        logger.warning(
            "adaptive pure tools run in the shared executor (ADAPTIVE_PURE_RUNNER="
            "executor): its containers see DATABASE_* and have network (F-14)"
        )
        return ExecutorSandbox()
    raise ValueError(f"unknown ADAPTIVE_PURE_RUNNER {kind!r}")


__all__ = [
    "AUTH_HEADER",
    "pure_runner_from_settings",
    "DockerIsolatedSandbox",
    "ServiceIsolatedSandbox",
    "sandbox_auth_headers",
]
