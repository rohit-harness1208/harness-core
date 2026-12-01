"""
Polaris CRM repository: TAM-end-user-scoped reads of HCP interactions.

ENG-465: parameterized DB reads for CRM-style questions ("across HCPs",
"last month in CRM", "logged interactions"). Designed for narrow tool use,
not for replacing python_executor + CSV charting — those stay primary for
heavy aggregations on fact_hcp_interactions.csv.

Tenant boundary is direct (`hcp_interactions.tenant_id`), unlike the post-call
sessions table which has to derive tenant via the users join.

Two TAM filters apply:
- HCP-side: HCP joins are restricted to the tenant's TAM `hcp` rows
  (`HCP.persona_id = tam_persona_id`), to exclude MSL duplicate `hcp` identities.
- Rep-side: the interaction's authoring user must be a TAM end-user
  (`users.persona = 'tam'` AND `roles.role_name = 'user'`), mirroring the CTE
  wrap on the query_db path so the parameterised tools never surface
  admin-authored rows or non-TAM (MSL / TLL) rep activity. Rows where
  `hcp_interactions.user_id IS NULL` are dropped by this inner join — Polaris
  cannot verify TAM membership for unattributed interactions.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import and_, or_, select

from libs.database.hcp_structured_models import HCP, HCPInteraction, Site
from libs.database.polaris_persona import get_tam_persona_id_for_tenant
from libs.database.sync_models import Role, User
from libs.database.sync_session import AsyncSessionLocal
from libs.database.tenant_repository import get_tenant_id_by_name
from libs.logging.logging import get_logger

logger = get_logger(__name__)

DEFAULT_LIMIT = 25
MAX_LIMIT = 50


def _clamp_limit(limit: Optional[int]) -> int:
    if limit is None:
        return DEFAULT_LIMIT
    if limit < 1:
        return 1
    return min(limit, MAX_LIMIT)


def _safe_uuid(value: Optional[str]) -> Optional[uuid.UUID]:
    """Parse a UUID string or return None — log when malformed so callers can debug."""
    if not value:
        return None
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        logger.warning("[polaris.crm] could not parse %r as UUID", value)
        return None


def _slim_interaction_row(
    interaction: HCPInteraction,
    hcp: Optional[HCP],
    site: Optional[Site],
) -> dict[str, Any]:
    return {
        "interaction_id": str(interaction.interaction_id),
        "interaction_ts": (
            interaction.interaction_ts.isoformat()
            if interaction.interaction_ts
            else None
        ),
        "interaction_type": interaction.interaction_type,
        "topic": interaction.topic,
        "notes": interaction.notes,
        "insight_text": interaction.insight_text,
        "source_system": interaction.source_system,
        "source_persona_name": interaction.source_persona_name,
        "source_product_name": interaction.source_product_name,
        "hcp_id": str(interaction.hcp_id) if interaction.hcp_id else None,
        "hcp_name": hcp.full_name if hcp else None,
        "site_id": str(interaction.site_id) if interaction.site_id else None,
        "site_name": site.site_name if site else None,
        "user_id": str(interaction.user_id) if interaction.user_id else None,
    }


def _full_interaction_row(
    interaction: HCPInteraction,
    hcp: Optional[HCP],
    site: Optional[Site],
) -> dict[str, Any]:
    base = _slim_interaction_row(interaction, hcp, site)
    base.update(
        {
            "source_interaction_id": interaction.source_interaction_id,
            "source_hcp_id": interaction.source_hcp_id,
            "source_persona_id": interaction.source_persona_id,
            "source_ecosystem_name": interaction.source_ecosystem_name,
            "alignment_id": (
                str(interaction.alignment_id) if interaction.alignment_id else None
            ),
            "product_id": (
                str(interaction.product_id) if interaction.product_id else None
            ),
            "aggregated_notes": interaction.aggregated_notes,
            "hcp": (
                {
                    "hcp_id": str(hcp.hcp_id),
                    "full_name": hcp.full_name,
                    "first_name": hcp.first_name,
                    "last_name": hcp.last_name,
                    "primary_specialty": hcp.primary_specialty,
                    "source_hcp_id": hcp.source_hcp_id,
                    "npi_number": hcp.npi_number,
                }
                if hcp
                else None
            ),
            "site": (
                {
                    "site_id": str(site.site_id),
                    "site_name": site.site_name,
                    "site_type": site.site_type,
                    "city": site.city,
                    "state": site.state,
                    "source_site_id": site.source_site_id,
                }
                if site
                else None
            ),
        }
    )
    return base


async def search_crm_interactions(
    tenant_name: str,
    *,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    hcp_id: Optional[str] = None,
    site_id: Optional[str] = None,
    user_id: Optional[str] = None,
    interaction_type: Optional[str] = None,
    topic_contains: Optional[str] = None,
    notes_contains: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """TAM-end-user-scoped search over hcp_interactions, joined with hcp + site for display.

    Rep scoping: the authoring user must have `persona='tam'` AND `roles.role_name='user'`.
    Interactions with NULL user_id are excluded (cannot verify TAM membership).
    HCP scoping: only TAM `hcp` rows are surfaced; null hcp_id is allowed through.
    """
    capped = _clamp_limit(limit)
    logger.info(
        "[polaris.crm.search] tenant=%s start=%s end=%s hcp=%s site=%s "
        "user=%s type=%s topic_q=%r notes_q=%r limit=%d",
        tenant_name,
        start_date.isoformat() if start_date else None,
        end_date.isoformat() if end_date else None,
        hcp_id,
        site_id,
        user_id,
        interaction_type,
        topic_contains,
        notes_contains,
        capped,
    )

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.crm.search] unknown tenant_name=%r — returning []",
            tenant_name,
        )
        return []

    tam_persona_id = await get_tam_persona_id_for_tenant(tenant_uuid)
    if not tam_persona_id:
        logger.warning(
            "[polaris.crm.search] no TAM persona for tenant=%s — returning []",
            tenant_name,
        )
        return []

    hcp_uuid = _safe_uuid(hcp_id)
    site_uuid = _safe_uuid(site_id)
    user_uuid = _safe_uuid(user_id)

    conditions = [
        HCPInteraction.tenant_id == tenant_uuid,
        User.persona == "tam",
        Role.role_name == "user",
    ]

    if start_date is not None:
        if start_date.tzinfo is None:
            start_date = start_date.replace(tzinfo=timezone.utc)
        conditions.append(HCPInteraction.interaction_ts >= start_date)
    if end_date is not None:
        if end_date.tzinfo is None:
            end_date = end_date.replace(tzinfo=timezone.utc)
        conditions.append(HCPInteraction.interaction_ts < end_date)
    if hcp_uuid:
        conditions.append(HCPInteraction.hcp_id == hcp_uuid)
    if site_uuid:
        conditions.append(HCPInteraction.site_id == site_uuid)
    if user_uuid:
        conditions.append(HCPInteraction.user_id == user_uuid)
    if interaction_type:
        conditions.append(HCPInteraction.interaction_type == interaction_type)
    if topic_contains:
        conditions.append(HCPInteraction.topic.ilike(f"%{topic_contains}%"))
    if notes_contains:
        conditions.append(HCPInteraction.notes.ilike(f"%{notes_contains}%"))

    # Polaris: only TAM-scoped HCP rows (exclude MSL duplicate hcp_id universe).
    conditions.append(
        or_(
            HCPInteraction.hcp_id.is_(None),
            HCP.persona_id == tam_persona_id,
        )
    )

    stmt = (
        select(HCPInteraction, HCP, Site)
        .join(User, User.id == HCPInteraction.user_id)
        .join(Role, Role.id == User.role_id)
        .outerjoin(HCP, HCPInteraction.hcp_id == HCP.hcp_id)
        .outerjoin(Site, HCPInteraction.site_id == Site.site_id)
        .where(and_(*conditions))
        .order_by(HCPInteraction.interaction_ts.desc().nulls_last())
        .limit(capped)
    )

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        rows = result.all()

    logger.info(
        "[polaris.crm.search] tenant=%s returned %d interaction(s)",
        tenant_name,
        len(rows),
    )
    return [_slim_interaction_row(i, h, s) for (i, h, s) in rows]


async def get_crm_interaction(
    tenant_name: str,
    interaction_id: str,
) -> Optional[dict[str, Any]]:
    """Return one tenant-scoped interaction with HCP + site detail, or None."""
    logger.info(
        "[polaris.crm.get] tenant=%s interaction_id=%s",
        tenant_name,
        interaction_id,
    )

    interaction_uuid = _safe_uuid(interaction_id)
    if not interaction_uuid:
        return None

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.crm.get] unknown tenant_name=%r — returning None",
            tenant_name,
        )
        return None

    tam_persona_id = await get_tam_persona_id_for_tenant(tenant_uuid)
    if not tam_persona_id:
        logger.warning(
            "[polaris.crm.get] no TAM persona for tenant=%s — returning None",
            tenant_name,
        )
        return None

    stmt = (
        select(HCPInteraction, HCP, Site)
        .join(User, User.id == HCPInteraction.user_id)
        .join(Role, Role.id == User.role_id)
        .outerjoin(HCP, HCPInteraction.hcp_id == HCP.hcp_id)
        .outerjoin(Site, HCPInteraction.site_id == Site.site_id)
        .where(
            HCPInteraction.interaction_id == interaction_uuid,
            HCPInteraction.tenant_id == tenant_uuid,
            User.persona == "tam",
            Role.role_name == "user",
            or_(
                HCPInteraction.hcp_id.is_(None),
                HCP.persona_id == tam_persona_id,
            ),
        )
    )

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        row = result.first()

    if not row:
        logger.info(
            "[polaris.crm.get] interaction_id=%s not found in tenant=%s",
            interaction_id,
            tenant_name,
        )
        return None

    interaction, hcp, site = row
    return _full_interaction_row(interaction, hcp, site)
