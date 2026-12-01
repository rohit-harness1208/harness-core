"""The routes a client pack adds to the app (permanent).

Each client pack's ``clients/<x>/api.py`` lists:

- ``ROUTERS``: routers only that client mounts, as ``(module, attribute)`` or
  ``(module, attribute, "logged")``. Loaded by name with today's handling when
  one fails to load: skipped, silently or with a log line.
- ``PROVIDER_ROUTES``: core routes the client opts into that need a
  client-supplied provider (``"territory"``, ``"alerts"``). Each is mounted only
  when that provider loads for the tenant, the old "capability check". Its
  route module is imported by name inside the same check, as the old client
  router was: any failure (no provider, a broken provider, or the module
  failing to import) is logged and the routes are skipped; the app still
  starts.

Moved out of ``api/legacy.py`` (``load_client_router``, ``PROVIDER_CHECKS``)
and ``api/app.py`` (``client_routers``), so client packs keep working after
``legacy.py`` is deleted. Same logs, same skips, same tenants get the same
routes: a client that does not list a provider route never runs its check
(a client that ships no alert source does not list ``"alerts"``; a tenant without a pack gets nothing and
logs only the "no client pack" line, as before).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType

from fastapi import APIRouter
from libs.logging.logging import get_logger

from control_plane.tenancy.services.packs import pack_location

logger = get_logger(__name__)

# A ``ROUTERS`` entry's third item: log a failed import, unless the module
# itself is absent (today's precall_usage handling). Without it a failed import
# or a missing attribute is skipped silently (today's analytics and compliance).
LOGGED = "logged"


@dataclass(frozen=True)
class ProviderRoute:
    """A core route mounted only when the client's provider loads.

    ``label`` names it in the logs (the old router's package name);
    ``provider`` looks the provider up for a tenant and raises ``LookupError``
    when the client ships none; ``module`` / ``attribute`` name the router,
    imported only after the provider loads (as the old client router was).
    """

    label: str
    provider: Callable[[str], object]
    module: str
    attribute: str


def client_pack(tenant: str) -> ModuleType | None:
    """``control_plane.clients.<tenant>.api``, loaded the way
    ``entrypoints/worker.py`` loads ``.worker``. No tenant, or a tenant without
    a pack: ``None``, and the app still starts, as before."""
    if not tenant:
        return None
    location = pack_location(tenant)
    package = location.package if location else f"control_plane.clients.{tenant}"
    try:
        return import_module(f"{package}.api")
    except ModuleNotFoundError as exc:
        if exc.name not in (package, f"{package}.api"):
            raise
        logger.info("no client pack for tenant %s; no client routers mounted", tenant)
        return None


def load_client_router(tenant: str, entry: tuple[str, ...]) -> APIRouter | None:
    """One ``ROUTERS`` entry: ``(module, attribute)`` or ``(module, attribute,
    "logged")``. ``None`` when today's app would have skipped it."""
    module, attribute, *options = entry
    logged = LOGGED in options
    label = module.rsplit(".", 1)[-1]
    try:
        return getattr(import_module(module), attribute)
    except ModuleNotFoundError as exc:
        # Absent for this tenant is expected; a broken import INSIDE the
        # package is not, and would otherwise 404 with nothing in the logs.
        if logged and exc.name != module:
            logger.exception(f"{label} router failed to import")
    except (ImportError, AttributeError):
        if logged:
            logger.exception(f"{label} router failed to import")
    return None


def load_provider_route(tenant: str, route: ProviderRoute) -> APIRouter | None:
    """The old capability check, then the router import, in one try (the old
    ``load_client_router`` provider branch). ``None`` when today's app would
    have skipped it."""
    try:
        route.provider(tenant)  # capability check
        return getattr(import_module(route.module), route.attribute)
    except LookupError:
        logger.info(
            f"{route.label}: no provider for tenant %s; routes not mounted", tenant
        )
    except Exception:
        # A broken/misconfigured provider (ValueError/TypeError/ImportError,
        # etc.) must not abort startup and take down unrelated APIs.
        logger.exception(
            f"{route.label}: provider for tenant %s failed to load; routes not mounted",
            tenant,
        )
    return None


def client_routers(pack: ModuleType | None, tenant: str) -> list[APIRouter]:
    """The routers in the pack's ``ROUTERS`` that load."""
    if pack is None:
        return []
    loaded = (load_client_router(tenant, entry) for entry in pack.ROUTERS)
    return [router for router in loaded if router is not None]


def provider_routers(
    pack: ModuleType | None,
    tenant: str,
    available: Mapping[str, ProviderRoute],
) -> list[APIRouter]:
    """The routers of the pack's ``PROVIDER_ROUTES`` whose provider loads, in
    the order the pack lists them."""
    if pack is None:
        return []
    routers: list[APIRouter] = []
    for name in getattr(pack, "PROVIDER_ROUTES", ()):
        route = available[name]  # an unknown name is a pack bug: fail at start
        router = load_provider_route(tenant, route)
        if router is not None:
            routers.append(router)
    return routers


__all__ = [
    "LOGGED",
    "ProviderRoute",
    "client_pack",
    "client_routers",
    "load_client_router",
    "load_provider_route",
    "provider_routers",
]
