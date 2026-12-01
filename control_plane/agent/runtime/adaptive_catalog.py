"""The data catalog of a deployment: one index per tenant, built on first use from the sources the
client's pack registers, put in front of the agent each turn (``AdaptiveAddon.begin_turn``)."""

from __future__ import annotations

from typing import Any, Callable, Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.catalog.describe import Describer
from control_plane.agent.adaptive.catalog.layer import (
    CatalogLayer,
    successful_call_args,
)
from control_plane.agent.adaptive.catalog.ports import CatalogSourceProvider
from control_plane.agent.adaptive.catalog.search import CatalogSearch
from control_plane.agent.adaptive.learning.embeddings import ConnectorEmbedder
from control_plane.agent.adaptive.learning.gateway_model import GatewayLearnerModel
from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.tenancy import get_tenant_context
from control_plane.tenancy.services.extensions import client_extensions

logger = get_logger(__name__)


class CatalogHub:
    """``layer_for(tenant)`` builds a ``CatalogLayer`` once per tenant; a tenant whose pack
    registers no ``CatalogSourceProvider`` simply has none."""

    def __init__(
        self,
        config: Any,
        *,
        provider_for: Optional[Callable[[str], Optional[CatalogSourceProvider]]] = None,
        search_factory: Optional[Callable[[], CatalogSearch]] = None,
        model_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.config = config
        self._provider_for = provider_for or self._extension_provider
        self._search_factory = search_factory or (
            lambda: CatalogSearch(ConnectorEmbedder())
        )
        self._model_factory = model_factory or self._gateway_model
        self._layers: dict[str, Optional[CatalogLayer]] = {}
        self._providers: dict[str, CatalogSourceProvider] = {}

    @staticmethod
    def _extension_provider(tenant_id: str) -> Optional[CatalogSourceProvider]:
        return client_extensions(tenant_id).get(CatalogSourceProvider, None)

    def _gateway_model(self) -> Any:
        return GatewayLearnerModel(
            LlmGateway.for_client(get_tenant_context().config),
            use_case=self.config.use_case,
        )

    def layer_for(self, tenant_id: str) -> Optional[CatalogLayer]:
        if tenant_id not in self._layers:
            provider = self._provider_for(tenant_id)
            if provider is None:
                self._layers[tenant_id] = None
            else:
                self._providers[tenant_id] = provider
                sources = provider.sources(tenant_id)
                describer = (
                    Describer(self._model_factory()) if self.config.describe else None
                )
                self._layers[tenant_id] = CatalogLayer(
                    sources,
                    self._search_factory(),
                    describer=describer,
                    k=self.config.k,
                    refresh_seconds=self.config.refresh_seconds,
                )
        return self._layers[tenant_id]

    async def prefetch(self, context: Any, request: str) -> str:
        """The block for the end of the system prompt; empty when there is nothing (never raises)."""
        try:
            layer = self.layer_for(context.tenant_id or "")
            if layer is None:
                return ""
            allowed = self._providers[context.tenant_id or ""].visible(context)
            return await layer.prefetch(request, allowed=allowed)
        except Exception as error:  # the catalog is an optimisation, never a failure
            logger.warning("[catalog] prefetch failed: %s", error)
            return ""

    async def warm(self, tenant_id: str) -> None:
        """Read, describe and index the tenant's sources now, so the first chat turn does not pay for
        it. Never raises."""
        try:
            layer = self.layer_for(tenant_id)
            if layer is not None:
                await layer.ensure()
                logger.info(
                    "[catalog] warm: %d entities for %s", len(layer.entities), tenant_id
                )
        except Exception as error:
            logger.warning("[catalog] warm-up failed for %s: %s", tenant_id, error)

    async def record(self, context: Any, request: str, messages: list) -> None:
        try:
            layer = self.layer_for(context.tenant_id or "")
            if layer is not None:
                await layer.record_turn(request, successful_call_args(messages))
        except Exception as error:
            logger.warning("[catalog] record failed: %s", error)


async def warm_catalog(tenant_id: str) -> None:
    """Startup hook: warm every add-on of the running kernel that has something to warm."""
    from control_plane.agent.kernel import current_kernel

    for addon in getattr(current_kernel().runtime, "addons", ()):
        warm = getattr(addon, "warm", None)
        if warm is not None:
            await warm(tenant_id)


def build_catalog() -> Optional[CatalogHub]:
    """The deployment's hub, or None unless ``adaptive.catalog.enabled`` in its config."""
    try:
        config = get_tenant_context().config.adaptive.catalog
    except Exception:
        return None
    if not config.enabled:
        return None
    logger.info("[adaptive] catalog on: k=%d describe=%s", config.k, config.describe)
    return CatalogHub(config)


__all__ = ["CatalogHub", "build_catalog", "warm_catalog"]
