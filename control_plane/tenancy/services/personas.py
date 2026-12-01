"""A tenant's personas, a user's persona assignment, and the TAM persona id.

Field (TAM) tools scope HCP and site data to the TAM persona, never to medical
duplicates; its ``personas.id`` is looked up per tenant and cached for the
process, including a missing one.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any

from libs.logging.logging import get_logger

from control_plane.database import engine
from control_plane.tenancy.domain.personas import Persona, PersonaAssignment
from control_plane.tenancy.repositories.personas import PersonaRepository

logger = get_logger(__name__)

TAM_PERSONA_CODE = "tam"

_tam_persona_id_cache: dict[uuid.UUID, uuid.UUID | None] = {}


def clear_tam_persona_id_cache() -> None:
    """Forget cached TAM persona ids (for tests)."""
    _tam_persona_id_cache.clear()


class PersonaService:
    def __init__(
        self,
        *,
        transaction: Callable[[], AbstractContextManager[Any]] | None = None,
        async_transaction: Callable[[], AbstractAsyncContextManager[Any]] | None = None,
    ) -> None:
        self._transaction = transaction or engine.transaction
        self._async_transaction = async_transaction or engine.async_transaction

    def list_personas(self, tenant_id: uuid.UUID) -> list[Persona]:
        with self._transaction() as session:
            return PersonaRepository(session).list_personas(tenant_id)

    def get_assignment(
        self, tenant_id: uuid.UUID, user_id: uuid.UUID
    ) -> PersonaAssignment | None:
        """The persona mapped to ``users.id`` ``user_id``, or ``None``."""
        with self._transaction() as session:
            return PersonaRepository(session).get_assignment(tenant_id, user_id)

    async def get_tam_persona_id(self, tenant_id: uuid.UUID) -> uuid.UUID | None:
        """``personas.id`` of the tenant's TAM persona, or ``None`` if missing."""
        if tenant_id in _tam_persona_id_cache:
            return _tam_persona_id_cache[tenant_id]

        async with self._async_transaction() as session:
            persona = await PersonaRepository(session).get_by_code_async(
                tenant_id, TAM_PERSONA_CODE
            )
        pid = persona.id if persona else None

        _tam_persona_id_cache[tenant_id] = pid
        if pid is None:
            logger.warning(
                "[polaris.persona] no TAM persona row for tenant_id=%s — Polaris "
                "HCP/site filters will return empty",
                tenant_id,
            )
        return pid
