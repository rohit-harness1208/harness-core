"""Rep dashboard aggregator.

One-shot entry point for the FE that assembles all three sections in parallel
(``territory``, ``usage``, ``peers``). Per-section endpoints exist alongside
for independent refreshes, but the aggregate endpoint is what the initial
page-load hits so the FE has a single loading state.

Scoping convention (shared with HCP directory / chat / scorecard)
================================================================
The FE passes ``provider_user_id`` — the field user to view. The backend
resolves the *effective* provider via the shared
``hcp_directory.routes.shared._resolve_provider_user_id``:

- no override, or override == the caller's own id  → the caller's own book;
- override != own AND caller is an admin role       → that rep's book;
- override != own AND caller is NOT admin           → 403.

Territory is scoped to that effective provider (alignment for TAM, ecosystem
for MSL/TLL); the rep's **persona** is derived from the effective
``provider_user_id`` via the user-seeder cache (same source the other surfaces
use), defaulting to tam. Usage stays the *caller's* own activity (not
provider-scoped — see usage_service); peers is scoped to the viewed rep's
**persona** cohort (anonymized, pre-call only — see peers_service).

Copied from ``rep_dashboard/services/rep_dashboard_service.py``. Changes: the
shared provider-user helper and the section services are this feature's
copies (a refused override raises ``RequestRejected``, which the route turns
back into the same 403); ``User`` is the auth copy; the persona is read
under the deployment's data tenant (``tenant_key()``), not the user's own
tenant or a fixed client name. The user seeder is still the old client code until the client packs
move (phase 10).
"""

from __future__ import annotations

import asyncio
from typing import Optional, Tuple

from libs.database.user_repository import get_auth_broker_sub_by_provider_user_id
from libs.logging.logging import get_logger

from control_plane.auth import User
from control_plane.features.field_insights.services.provider_user import (
    _resolve_provider_user_id,
)
from control_plane.features.field_insights.services.rep_dashboard.peers import (
    get_peers,
)
from control_plane.features.field_insights.services.rep_dashboard.territory import (
    get_territory,
)
from control_plane.features.field_insights.services.rep_dashboard.usage import (
    get_usage,
)
from control_plane.tenancy import client_user_directory, tenant_key

logger = get_logger(__name__)


class RepDashboardService:
    """Coordinates the three section services for a single rep."""

    @staticmethod
    async def get_dashboard(
        user: User,
        provider_user_id: Optional[str] = None,
    ) -> dict:
        persona, provider = _resolve_view(user, provider_user_id)

        territory, usage, peers = await asyncio.gather(
            get_territory(user, persona=persona, rep=provider),
            _usage_for(user, persona, provider),
            get_peers(user, persona=persona),
        )

        return {
            "persona": persona,
            "provider_user_id": provider,
            "territory": territory,
            "usage": usage,
            "peers": peers,
        }

    @staticmethod
    async def get_territory_section(
        user: User,
        provider_user_id: Optional[str] = None,
    ) -> dict:
        persona, provider = _resolve_view(user, provider_user_id)
        return await get_territory(user, persona=persona, rep=provider)

    @staticmethod
    async def get_usage_section(
        user: User, provider_user_id: Optional[str] = None
    ) -> dict:
        persona, provider = _resolve_view(user, provider_user_id)
        return await _usage_for(user, persona, provider)

    @staticmethod
    async def get_peers_section(
        user: User, provider_user_id: Optional[str] = None
    ) -> dict:
        # Persona of the viewed rep (admin override allowed; else self) — so an
        # admin viewing a rep sees that rep's persona cohort, matching what the
        # rep sees on their own dashboard.
        persona, _provider = _resolve_view(user, provider_user_id)
        return await get_peers(user, persona=persona)


def _persona_from_seeder(tenant: str, provider_user_id: Optional[str]) -> Optional[str]:
    """Resolve a rep's persona from the user-seeder cache (loaded at startup),
    matching how HCP directory / scorecard resolve the selected user's persona.
    Returns None if unknown so the caller can fall back."""
    if not provider_user_id:
        return None
    try:
        data = (
            client_user_directory(tenant).get_user_data(tenant, provider_user_id) or {}
        )
    except Exception:  # pragma: no cover - defensive
        logger.exception(
            "rep-dashboard: seeder persona lookup failed for %s", provider_user_id
        )
        return None
    persona = (data.get("persona") or data.get("persona_code") or "").strip().lower()
    return persona or None


def _resolve_view(
    user: User,
    provider_user_id: Optional[str],
) -> Tuple[str, Optional[str]]:
    """Return ``(persona, effective_provider_user_id)``.

    ``effective_provider_user_id`` is the field user whose territory to show —
    the caller's own, or (admin only) the requested override. Raises 403 via
    ``_resolve_provider_user_id`` if a non-admin requests another rep. Persona
    is that provider's, read from the seeder cache, defaulting to tam.
    """
    effective = (
        _resolve_provider_user_id(user, provider_user_id) or ""
    ).strip() or None

    persona = _persona_from_seeder(tenant_key(), effective)
    return persona or "tam", effective


async def _usage_for(user: User, persona: str, provider: Optional[str]) -> dict:
    """Usage payload for the resolved view.

    Caller's own activity by default; when an HQ/admin has selected a *different*
    rep (``provider`` != the caller's own handle), scope usage to that rep by
    resolving their ``auth_broker_sub`` and passing it as ``sub_override``.
    Authorization was already enforced by ``_resolve_view``. A selected rep with
    no sub (never logged in) has no attributable activity → unavailable.
    """
    own = (user.provider_user_id or "").strip()
    if provider and provider != own:
        rep_sub = await get_auth_broker_sub_by_provider_user_id(provider)
        if not rep_sub:
            return {"available": False, "reason": "rep-no-usage", "tiles": []}
        return await get_usage(user, persona=persona, sub_override=rep_sub)
    return await get_usage(user, persona=persona)
