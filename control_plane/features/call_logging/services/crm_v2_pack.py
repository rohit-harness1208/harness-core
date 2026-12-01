"""The tenant's client's CRM v2 code, and every client's Crm v2 providers.

``crm_v2_pack(tenant)`` replaces the old ``import_module(
"libs.tenant_configs.<tenant>.crm_v2...")`` lookups: the pack named exactly
``tenant`` (``client_pack_extensions``: a name that is not exactly a client's,
blank included, raises the ``ModuleNotFoundError`` that import raised), and each
accessor fails where the old import failed. ``build_default_registry()`` is the old
``libs.integrations.crm_v2.activate`` discovery over the client packs: every
client's enabled providers, in client-name order.
"""

from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm.registry import (
    CrmProviderRegistry,
)
from control_plane.features.call_logging.extension_points import CrmV2Pack
from control_plane.tenancy import client_extensions, client_pack_extensions
from control_plane.tenancy.services.client_config import client_names

# Same logger as the old discovery, so its log lines are unchanged.
logger = get_logger("libs.integrations.crm_v2.activate")


def crm_v2_pack(tenant: str) -> CrmV2Pack:
    """The tenant's client's ``CrmV2Pack``."""
    return client_pack_extensions(tenant).get(CrmV2Pack)


def build_default_registry() -> CrmProviderRegistry:
    """A registry with every client's enabled Crm v2 provider attached."""
    registry = CrmProviderRegistry()
    for client in client_names():
        pack = client_extensions(client).get(CrmV2Pack, None)
        if pack is None:
            continue
        for provider in pack.providers():
            if provider.is_enabled:
                registry.attach(provider)
            else:
                logger.info("Skipping disabled Crm provider %r", provider.get_key())
    return registry
