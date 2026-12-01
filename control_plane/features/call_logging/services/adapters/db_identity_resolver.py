"""DbIdentityResolver — IdentityResolverPort over the identity DB repos.

Thin, clean re-home of the v1 god class's identity lookups: it delegates to
``external_crm_mapping_repository`` (mappings/names/territories) and
``user_repository`` (persona). Repos are injectable so the adapter unit-tests
without a database.

Copied from ``integrations/v2/adapters/identity/db_identity_resolver.py``.
Changes: imports point at this feature's copies (and connectors' recorded
copies); a blank tenant is passed on as ``None``, so the repository uses the
deployment's tenant instead of a fixed client name.
"""

from typing import Any

from control_plane.features.call_logging.domain.ports.identity_resolver import (
    IdentityResolverPort,
)


class DbIdentityResolver(IdentityResolverPort):
    def __init__(self, mappings_repo=None, user_repo=None):
        if mappings_repo is None:
            from control_plane.features.call_logging.services.stores import (
                external_crm_mappings as mappings_repo,
            )
        if user_repo is None:
            from libs.database import user_repository as user_repo
        self._mappings = mappings_repo
        self._users = user_repo

    def persona_for(self, provider_user_id: str, tenant: str = "") -> str | None:
        return self._users.get_persona_by_provider_user_id(provider_user_id, tenant)

    def hcp_name(self, mdm_id: str) -> str:
        return self._mappings.get_hcp_name_from_mdm_id(mdm_id)

    def hco_name(self, corp_id: str) -> str:
        return self._mappings.get_hco_name_from_corp_id(corp_id)

    def mapping_by_acme_id(
        self, entity_type: str, acme_id: str
    ) -> dict[str, Any] | None:
        return self._mappings.get_mapping_by_type_and_acme_id(
            entity_type, acme_id
        )

    def mapping_by_provider_id(
        self, provider_id: str, entity_type: str | None = None
    ) -> dict[str, Any] | None:
        return self._mappings.get_mapping_by_provider_id(provider_id, entity_type)

    def tam_territories(self, tam_provider_id: str, ctx: str | None = None) -> list:
        return self._mappings.get_tam_territories(tam_provider_id, ctx)

    def upsert_mapping(
        self,
        entity_type: str,
        acme_id: str,
        provider_id: str,
        provider_name: str | None = None,
        tenant: str = "",
    ) -> None:
        self._mappings.upsert_mapping(
            entity_type=entity_type,
            acme_id=acme_id,
            provider_id=provider_id,
            provider_name=provider_name,
            tenant=tenant or None,
        )

    def search_reps(
        self, query: str, tenant: str = "", limit: int = 20
    ) -> list[dict[str, str]]:
        return self._mappings.search_reps(query, tenant=tenant or None, limit=limit)

    def search_hcps(
        self, query: str, tenant: str = "", limit: int = 25
    ) -> list[dict[str, str]]:
        return self._mappings.search_hcps(query, tenant=tenant or None, limit=limit)

    def search_hcos(
        self, query: str, tenant: str = "", limit: int = 25
    ) -> list[dict[str, str]]:
        return self._mappings.search_hcos(query, tenant=tenant or None, limit=limit)

    def products(self, tenant: str = "") -> list[dict[str, str]]:
        return self._mappings.get_products(tenant=tenant or None)
