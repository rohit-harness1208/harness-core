"""
Polaris entity resolver: name -> candidate list for HCPs and Sites.

ENG-465 requires that ambiguous names ALWAYS go through a candidate list +
user confirmation before the agent runs HCP/site-scoped rollups. This module
returns the candidates; the agent layer enforces disambiguation.

Strategy (v1, no pg_trgm dependency):
  1. Pull a bounded set of tenant rows (capped by FETCH_CAP) — name + display fields.
  2. Score with rapidfuzz against the user-provided name (token_set_ratio handles
     "Dr. John Smith" vs "Smith, John MD" reasonably well).
  3. Return top-N candidates with score so the agent can decide on disambiguation.

If the tenant has more rows than FETCH_CAP, the function ILIKE-prefilters by the
first whitespace token of the name to keep the candidate pool bounded. This is
imperfect (misses "Smith" when user types "John Smith" if "Smith" comes first),
so the fallback widens to ILIKE on any token.

HCP and site candidates are restricted to the tenant's **TAM** dimension rows
(Polaris does not resolve MSL duplicate identities).
"""

from __future__ import annotations

import re
from typing import Any, Optional

from rapidfuzz import fuzz, process
from sqlalchemy import or_, select

from libs.database.hcp_structured_models import HCP, Site
from libs.database.polaris_persona import get_tam_persona_id_for_tenant
from libs.database.sync_session import AsyncSessionLocal
from libs.database.tenant_repository import get_tenant_id_by_name
from libs.logging.logging import get_logger

logger = get_logger(__name__)

DEFAULT_TOP_N = 5
MAX_TOP_N = 10
FETCH_CAP = 5000  # Safety cap on candidate pool pulled into memory.
_TOKEN_SPLIT = re.compile(r"\s+")


def _clamp_top_n(top_n: Optional[int]) -> int:
    if top_n is None:
        return DEFAULT_TOP_N
    if top_n < 1:
        return 1
    return min(top_n, MAX_TOP_N)


def _name_tokens(name: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(name.strip()) if t]


async def search_hcp_by_name(
    tenant_name: str,
    name: str,
    *,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return top HCP candidates whose `full_name` matches the input.

    Each candidate dict includes: hcp_id (UUID str), full_name, source_hcp_id,
    npi_number, primary_specialty, match_score (0-100). The agent must show
    these to the user when more than one candidate scores comparably.
    """
    capped_top = _clamp_top_n(top_n)
    logger.info(
        "[polaris.resolver.hcp] tenant=%s name=%r top_n=%d",
        tenant_name,
        name,
        capped_top,
    )

    if not name or not name.strip():
        return []

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.resolver.hcp] unknown tenant_name=%r — returning []",
            tenant_name,
        )
        return []

    tam_persona_id = await get_tam_persona_id_for_tenant(tenant_uuid)
    if not tam_persona_id:
        logger.warning(
            "[polaris.resolver.hcp] no TAM persona for tenant=%s — returning []",
            tenant_name,
        )
        return []

    tokens = _name_tokens(name)
    ilike_clauses = (
        [HCP.full_name.ilike(f"%{tok}%") for tok in tokens] if tokens else []
    )

    stmt = select(
        HCP.hcp_id,
        HCP.full_name,
        HCP.source_hcp_id,
        HCP.npi_number,
        HCP.primary_specialty,
    ).where(
        HCP.tenant_id == tenant_uuid,
        HCP.persona_id == tam_persona_id,
        HCP.full_name.is_not(None),
    )
    if ilike_clauses:
        stmt = stmt.where(or_(*ilike_clauses))
    stmt = stmt.limit(FETCH_CAP)

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        rows = result.all()

    logger.debug(
        "[polaris.resolver.hcp] candidate pool size=%d (cap=%d)",
        len(rows),
        FETCH_CAP,
    )

    if not rows:
        # Fallback: no token matches. Pull a bounded sample and fuzzy across it.
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(
                    HCP.hcp_id,
                    HCP.full_name,
                    HCP.source_hcp_id,
                    HCP.npi_number,
                    HCP.primary_specialty,
                )
                .where(
                    HCP.tenant_id == tenant_uuid,
                    HCP.persona_id == tam_persona_id,
                    HCP.full_name.is_not(None),
                )
                .limit(FETCH_CAP)
            )
            rows = result.all()
        logger.debug(
            "[polaris.resolver.hcp] fallback pool size=%d (no token matches)",
            len(rows),
        )
        if not rows:
            return []

    # rapidfuzz expects a list of choices (strings)
    name_lower = name.strip().lower()
    choices_lower = [(r.full_name or "").lower() for r in rows]
    scored = process.extract(
        name_lower,
        choices_lower,
        scorer=fuzz.token_set_ratio,
        limit=capped_top,
    )

    candidates: list[dict[str, Any]] = []
    for _matched_name_lower, score, idx in scored:
        row = rows[idx]
        candidates.append(
            {
                "hcp_id": str(row.hcp_id),
                "full_name": row.full_name,
                "source_hcp_id": row.source_hcp_id,
                "npi_number": row.npi_number,
                "primary_specialty": row.primary_specialty,
                "match_score": int(score),
            }
        )

    logger.info(
        "[polaris.resolver.hcp] tenant=%s name=%r returning %d candidate(s)",
        tenant_name,
        name,
        len(candidates),
    )
    return candidates


async def search_site_by_name(
    tenant_name: str,
    name: str,
    *,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return top site candidates whose `site_name` matches the input."""
    capped_top = _clamp_top_n(top_n)
    logger.info(
        "[polaris.resolver.site] tenant=%s name=%r top_n=%d",
        tenant_name,
        name,
        capped_top,
    )

    if not name or not name.strip():
        return []

    tenant_uuid = get_tenant_id_by_name(tenant_name)
    if not tenant_uuid:
        logger.warning(
            "[polaris.resolver.site] unknown tenant_name=%r — returning []",
            tenant_name,
        )
        return []

    tam_persona_id = await get_tam_persona_id_for_tenant(tenant_uuid)
    if not tam_persona_id:
        logger.warning(
            "[polaris.resolver.site] no TAM persona for tenant=%s — returning []",
            tenant_name,
        )
        return []

    tokens = _name_tokens(name)
    ilike_clauses = (
        [Site.site_name.ilike(f"%{tok}%") for tok in tokens] if tokens else []
    )

    stmt = select(
        Site.site_id,
        Site.site_name,
        Site.source_site_id,
        Site.source_corp_id,
        Site.site_type,
        Site.city,
        Site.state,
    ).where(
        Site.tenant_id == tenant_uuid,
        Site.persona_id == tam_persona_id,
        Site.site_name.is_not(None),
    )
    if ilike_clauses:
        stmt = stmt.where(or_(*ilike_clauses))
    stmt = stmt.limit(FETCH_CAP)

    async with AsyncSessionLocal() as db:
        result = await db.execute(stmt)
        rows = result.all()

    logger.debug(
        "[polaris.resolver.site] candidate pool size=%d (cap=%d)",
        len(rows),
        FETCH_CAP,
    )

    if not rows:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(
                    Site.site_id,
                    Site.site_name,
                    Site.source_site_id,
                    Site.source_corp_id,
                    Site.site_type,
                    Site.city,
                    Site.state,
                )
                .where(
                    Site.tenant_id == tenant_uuid,
                    Site.persona_id == tam_persona_id,
                    Site.site_name.is_not(None),
                )
                .limit(FETCH_CAP)
            )
            rows = result.all()
        logger.debug(
            "[polaris.resolver.site] fallback pool size=%d (no token matches)",
            len(rows),
        )
        if not rows:
            return []

    name_lower = name.strip().lower()
    choices_lower = [(r.site_name or "").lower() for r in rows]
    scored = process.extract(
        name_lower,
        choices_lower,
        scorer=fuzz.token_set_ratio,
        limit=capped_top,
    )

    candidates: list[dict[str, Any]] = []
    for _matched_name_lower, score, idx in scored:
        row = rows[idx]
        candidates.append(
            {
                "site_id": str(row.site_id),
                "site_name": row.site_name,
                "source_site_id": row.source_site_id,
                "source_corp_id": row.source_corp_id,
                "site_type": row.site_type,
                "city": row.city,
                "state": row.state,
                "match_score": int(score),
            }
        )

    logger.info(
        "[polaris.resolver.site] tenant=%s name=%r returning %d candidate(s)",
        tenant_name,
        name,
        len(candidates),
    )
    return candidates
