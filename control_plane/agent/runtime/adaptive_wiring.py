"""How the adaptive add-on's services are wired in a deployment (the kernel hands it over).

``default_services`` builds the ``AdaptiveServices`` the add-on runs on: the client's tool
store (``adaptive.tool_store`` of its ``config.yaml``), the deployment's sandbox for pure
tools in their own isolated container, deny-all approvals unless the trust layer is on,
and the optional trust layer and gateway hygiene (both off unless the deployment turns
them on). The kernel's sandbox and store are resolved on first use, so nothing connects
at import time.
"""

from __future__ import annotations

from typing import Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.ports import Approver, Snapshot, ToolStore
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.system import (
    DenyAllApprover,
    InMemoryArtifactStore,
    SystemClock,
    UuidIds,
)
from control_plane.agent.adaptive.trust.wiring import build_trust
from control_plane.agent.runtime.adaptive_catalog import build_catalog
from control_plane.agent.runtime.adaptive_learning import attach_curator, build_learning
from control_plane.config import get_settings
from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.connectors.llm.guard import build_hygiene
from control_plane.connectors.sandbox.base import Sandbox
from control_plane.connectors.sandbox.isolated import pure_runner_from_settings
from control_plane.tenancy import get_tenant_context

logger = get_logger(__name__)


class KernelSandbox(Sandbox):
    """The deployment's sandbox (``kernel.sandbox``), resolved on first use."""

    name = "kernel"

    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        from control_plane.agent.kernel import current_kernel

        return await current_kernel().sandbox.run(
            code, workdir=workdir, timeout=timeout, data_tar_base64=data_tar_base64
        )


class KernelToolStore(ToolStore):
    """The deployment's tool store (``kernel.tool_store``: memory, file or db,
    by the client's ``tool_store``), resolved on first use."""

    @property
    def inner(self) -> ToolStore:
        from control_plane.agent.kernel import current_kernel

        return current_kernel().tool_store

    async def load(self, scope: Scope) -> Snapshot:
        return await self.inner.load(scope)

    async def append(
        self, scope: Scope, events, *, actor, expected_catalog_version=None
    ):
        return await self.inner.append(
            scope,
            events,
            actor=actor,
            expected_catalog_version=expected_catalog_version,
        )

    async def read_log(self, scope: Scope, after_seq: int = 0):
        return await self.inner.read_log(scope, after_seq)

    async def promote(self, scope: Scope, tool, version_hash, decision, **kwargs):
        return await self.inner.promote(scope, tool, version_hash, decision, **kwargs)


def _client_gateway() -> LlmGateway:
    """The LLM gateway of the running client (built on first guard call)."""
    return LlmGateway.for_client(get_tenant_context().config)


def _data_refs() -> bool:
    try:
        return bool(get_tenant_context().config.adaptive.data_refs)
    except Exception:  # no client config known (unit tests)
        return False


def default_services(approver: Optional[Approver] = None) -> AdaptiveServices:
    """Process-wide defaults: the client's tool store (``tool_store`` in its
    ``config.yaml``; memory unless set), the deployment's sandbox, deny-all
    approvals."""
    clock, ids = SystemClock(), UuidIds()
    store = KernelToolStore()
    # The trust layer (external tools, credentials, approvals): None unless the
    # deployment turns it on, and then risky capabilities go to people.
    trust = build_trust(get_settings().adaptive_trust, store, clock, ids)
    # Gateway hygiene (guard model, PII scrubbing): None unless the deployment
    # turns it on (``adaptive_hygiene``); nothing in the call path changes then.
    hygiene = build_hygiene(get_settings().adaptive_hygiene, _client_gateway)
    services = AdaptiveServices(
        store=store,
        learning=build_learning(store, ids, clock),
        hygiene=hygiene,
        # pure tools get their own isolated container, never the shared executor
        executor=SandboxToolExecutor(pure_runner_from_settings(), clock, ids),
        clock=clock,
        ids=ids,
        approver=approver or (trust.approver if trust else DenyAllApprover()),
        artifacts=InMemoryArtifactStore(),
        trust=trust,
        catalog=build_catalog(),
        data_refs=_data_refs(),
    )
    attach_curator(services)
    return services


__all__ = ["KernelSandbox", "KernelToolStore", "default_services"]
