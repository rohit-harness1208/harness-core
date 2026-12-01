"""The deployed client's extensions: what its pack plugs into core code.

``get_extensions()`` builds one ``ExtensionRegistry`` per process and lets the
client pack fill it: ``control_plane.clients.<client>.extensions`` defines
``register(registry)``. The module is loaded by name, the way the api and
worker load ``clients/<x>/api.py`` and ``worker.py``, so tenancy never imports
a client pack. Core code then asks for an extension point by its type, e.g.
``get_extensions().get(BasePromptProvider)``.

A client without an ``extensions`` module gets an empty registry: asking for a
point raises ``MissingExtension`` (a ``LookupError``, as the old
``libs.tenant_contract.registry`` lookups raised for a tenant without the
module). A pack whose module fails to import for another reason fails loudly.

Lookups by tenant (``client_extensions``, ``client_pack_extensions``) pick a
pack by name, but callers pass the tenant whose data they work on. This
deployment's data tenant therefore names this deployment's own pack
(``TenantContext.name``): where the two differ (a client running its own pack
over another tenant's data), the data stays the data tenant's and the pack
stays the client's. Any other tenant names its own pack, as before.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from importlib.util import find_spec

from control_plane.tenancy.domain.extensions import ExtensionRegistry
from control_plane.tenancy.domain.user_directory import UserDirectory
from control_plane.tenancy.services.client_config import (
    ClientConfigError,
    find_client_config,
)
from control_plane.tenancy.services.packs import pack_location, pack_module
from control_plane.tenancy.services.tenant_context import get_tenant_context

PACKAGE = "control_plane.clients"


def load_extensions(client: str) -> ExtensionRegistry:
    """A registry filled by ``client``'s pack (empty when it has none), then by
    the config-driven defaults for every point the pack left empty
    (``control_plane.sdk.pack_defaults``, loaded by name)."""
    registry = ExtensionRegistry()
    module = pack_module(client, "extensions")
    if module is not None:
        module.register(registry)
    location = pack_location(client)
    if location is not None:
        defaults = import_module("control_plane.sdk.pack_defaults")
        defaults.apply_config_defaults(
            registry, find_client_config(client), location.directory
        )
    return registry


@cache
def get_extensions() -> ExtensionRegistry:
    """The deployed client's registry (``TENANT_NAME``'s canonical client),
    built on first use."""
    return load_extensions(get_tenant_context().name)


def client_extensions(tenant_id: str | None) -> ExtensionRegistry:
    """The registry of the pack the caller's tenant names.

    The old ``libs.tenant_contract.registry`` getters chose the client module
    from the tenant each caller passed (stripped and lowercased, no alias
    lookup), and some callers pass a fallback tenant of their own. This keeps
    that choice: a blank tenant raises ``ValueError("tenant_id is required")``
    as they did; a tenant that is not a client (an alias included) raises the
    ``ModuleNotFoundError`` they raised for its missing package; and a point
    the client's pack does not register raises ``MissingExtension`` (a
    ``LookupError``, as they raised for a client without that module). One
    registry per client, built on first use.
    """
    if not tenant_id or not str(tenant_id).strip():
        raise ValueError("tenant_id is required")
    return client_pack_extensions(_pack_for(str(tenant_id).strip().lower()))


def client_pack_extensions(client: str) -> ExtensionRegistry:
    """The registry of the pack named exactly ``client``.

    For the old lookups that imported ``libs.tenant_configs.<client>...`` by
    path with the name as given (no stripping, lowercasing or aliases): a name
    that is not exactly a client's, blank included, raises the
    ``ModuleNotFoundError`` that import raised.
    """
    client = _pack_for(client)
    if not _is_client(client):
        old_package = f"libs.tenant_configs.{client}"
        raise ModuleNotFoundError(f"No module named {old_package!r}", name=old_package)
    return _client_registry(client)


def _pack_for(tenant: str) -> str:
    """The pack ``tenant`` names: this deployment's own for its data tenant.

    A process without a known deployment tenant (scripts, some tests) cannot
    tell, so ``tenant`` names its own pack there.
    """
    try:
        context = get_tenant_context()
    except (ClientConfigError, ValueError):
        return tenant
    return context.name if tenant == context.data_tenant else tenant


def resolve_client_alias(tenant_name: str) -> str:
    """``tenant_name`` stripped and lowercased, with any client's alias replaced
    by that client's name (the old ``registry.resolve_tenant_alias``: aliases
    of every client, not only the deployed one; other names unchanged)."""
    normalized = str(tenant_name or "").strip().lower()
    try:
        return find_client_config(normalized).name
    except ClientConfigError:
        return normalized


def client_user_directory(tenant_id: str | None) -> UserDirectory:
    """The user directory of the tenant's client: the old
    ``get_user_seeder_provider(tenant_id)``, with its errors."""
    return client_extensions(tenant_id).get(UserDirectory)


@cache
def _is_client(client: str) -> bool:
    if pack_location(client) is not None:
        return True
    try:
        return find_spec(f"{PACKAGE}.{client}") is not None
    except (ImportError, ValueError):
        return False


@cache
def _client_registry(client: str) -> ExtensionRegistry:
    return load_extensions(client)


__all__ = [
    "client_extensions",
    "client_pack_extensions",
    "resolve_client_alias",
    "client_user_directory",
    "get_extensions",
    "load_extensions",
]
