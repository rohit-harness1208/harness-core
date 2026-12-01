"""Polaris-only persona helpers.

Polaris HQ tools scope HCP/site dimensions to the field persona (TAM), not MSL
medical duplicates — see ENG-466 discussion. TAM persona_id is resolved from
`personas` per tenant (never from environment variables).
"""

from __future__ import annotations

import uuid

from sqlalchemy import func, select

from libs.database.sync_models import Persona
from libs.database.sync_session import AsyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Matches `TAM_PERSONA_CODE` in `hcp_structured_loader.py`
TAM_PERSONA_CODE = "tam"

_tam_persona_id_cache: dict[uuid.UUID, uuid.UUID | None] = {}


def clear_tam_persona_id_cache() -> None:
    """Test hook: reset cached TAM persona ids."""
    _tam_persona_id_cache.clear()


async def get_tam_persona_id_for_tenant(tenant_id: uuid.UUID) -> uuid.UUID | None:
    """Return `personas.id` for the tenant's TAM persona, or None if missing."""
    if tenant_id in _tam_persona_id_cache:
        return _tam_persona_id_cache[tenant_id]

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(Persona.id).where(
                Persona.tenant_id == tenant_id,
                func.lower(Persona.persona_code) == TAM_PERSONA_CODE,
            )
        )
        pid: uuid.UUID | None = result.scalar_one_or_none()

    _tam_persona_id_cache[tenant_id] = pid
    if pid is None:
        logger.warning(
            "[polaris.persona] no TAM persona row for tenant_id=%s — Polaris "
            "HCP/site filters will return empty",
            tenant_id,
        )
    return pid
