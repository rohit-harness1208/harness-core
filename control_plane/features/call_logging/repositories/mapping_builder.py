"""The Crm mapping builder's SQL: who the field users are, the client's HCP
account ids, and the batched ``external_crm_mappings`` upsert.

Copied from ``processors/crm_mapping_builder.py`` (the three database parts of
``CrmMappingBuilder``; the rest is ``services/mapping_builder.py``). Same SQL.
Changes: the queries run on the caller's ``Session`` instead of a
``SyncSessionLocal()`` each, and the upsert never commits: the service opens
one ``transaction()`` per batch (and per row on a failed batch), which commits
or rolls back at the same points the old ``commit()`` / ``rollback()`` did.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Result
from sqlalchemy.orm import Session

from control_plane.database.models.call_logging import ExternalCrmMapping

_FIELD_USERS = text(
    """
    SELECT DISTINCT btrim(u.provider_user_id) AS provider_user_id
    FROM public.users u
    JOIN public.tenants t
      ON t.id = u.tenant_id
    LEFT JOIN public.persona_mapping pm
      ON pm.tenant_id = u.tenant_id
     AND pm.user_id = u.id
    LEFT JOIN public.personas p
      ON p.tenant_id = pm.tenant_id
     AND p.id = pm.persona_id
    WHERE t.tenant_name = :tenant_name
      AND lower(coalesce(p.persona_code, u.persona, 'tam')) = :persona
      AND u.provider_user_id IS NOT NULL
      AND btrim(u.provider_user_id) <> ''
    ORDER BY btrim(u.provider_user_id)
    """
)

_HCP_ACCOUNTS = text(
    """
    SELECT DISTINCT
        btrim(h.source_hcp_id) AS hcp_mdm_id,
        btrim(s.source_site_id) AS site_mdm_id,
        btrim(coalesce(parent.source_site_id, s.source_corp_id))
            AS corp_mdm_id
    FROM public.hcp h
    JOIN public.tenants t
      ON t.id = h.tenant_id
    LEFT JOIN public.hcp_affiliation ha
      ON ha.tenant_id = h.tenant_id
     AND ha.hcp_id = h.hcp_id
     AND coalesce(ha.is_primary, true) IS TRUE
    LEFT JOIN public.site s
      ON s.tenant_id = h.tenant_id
     AND s.site_id = ha.site_id
    LEFT JOIN public.site parent
      ON parent.tenant_id = s.tenant_id
     AND parent.site_id = s.parent_site_id
    WHERE t.tenant_name = :tenant_name
      AND h.source_hcp_id IS NOT NULL
      AND btrim(h.source_hcp_id) <> ''
    ORDER BY
        btrim(h.source_hcp_id),
        btrim(s.source_site_id),
        btrim(coalesce(parent.source_site_id, s.source_corp_id))
    """
)


class MappingBuilderRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def field_user_rows(self, tenant_id: str, persona: str) -> Result:
        """The tenant's field users of ``persona`` (rows with provider_user_id)."""
        return self._session.execute(
            _FIELD_USERS,
            {"tenant_name": tenant_id, "persona": persona.strip().lower()},
        )

    def hcp_account_rows(self, tenant_id: str) -> Result:
        """dim_hcp-shaped rows: hcp_mdm_id, site_mdm_id, corp_mdm_id."""
        return self._session.execute(_HCP_ACCOUNTS, {"tenant_name": tenant_id})

    def upsert_mappings(self, mappings: List[Dict[str, Any]]) -> None:
        """INSERT ... ON CONFLICT (type, acme_id, provider) DO UPDATE, in a
        savepoint (rolled back and re-raised on failure)."""
        stmt = insert(ExternalCrmMapping).values(
            [
                {
                    "type": mapping["type"],
                    "acme_id": mapping["acme_id"],
                    "provider": mapping["provider"],
                    "provider_id": mapping["provider_id"],
                    "provider_value": mapping["provider_value"],
                    "provider_name": mapping.get("provider_name", None),
                    "tenant": mapping["tenant"],
                }
                for mapping in mappings
            ]
        )
        # On conflict (type, acme_id, provider), update all fields except created_at
        upsert_stmt = stmt.on_conflict_do_update(
            index_elements=["type", "acme_id", "provider"],
            set_={
                "provider_id": stmt.excluded.provider_id,
                "provider_value": stmt.excluded.provider_value,
                "provider_name": stmt.excluded.provider_name,
                "tenant": stmt.excluded.tenant,
                "updated_at": datetime.utcnow(),
            },
        )
        with self._session.begin_nested():
            self._session.execute(upsert_stmt)
