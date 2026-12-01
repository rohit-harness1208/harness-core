"""IdentityResolverPort — resolve people/orgs across acme ↔ CRM ids.

The product seam over the identity DB (persona, HCP/HCO/TAM names, the
acme↔provider mapping table, TAM territories). Implemented by
`DbIdentityResolver` over `external_crm_mapping_repository` + `user_repository`.

Copied from ``integrations/v2/domain/ports/identity_resolver.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from abc import ABC, abstractmethod
from typing import Any


class IdentityResolverPort(ABC):
    @abstractmethod
    def persona_for(self, provider_user_id: str, tenant: str = "") -> str | None:
        """The field user's mapped persona code (e.g. 'os')."""

    @abstractmethod
    def hcp_name(self, mdm_id: str) -> str:
        """HCP display name for an MDM id (empty if unknown)."""

    @abstractmethod
    def hco_name(self, corp_id: str) -> str:
        """HCO display name for a corp id (empty if unknown)."""

    @abstractmethod
    def mapping_by_acme_id(
        self, entity_type: str, acme_id: str
    ) -> dict[str, Any] | None:
        """acme id → CRM mapping row for an entity type (e.g. provider id)."""

    @abstractmethod
    def mapping_by_provider_id(
        self, provider_id: str, entity_type: str | None = None
    ) -> dict[str, Any] | None:
        """Reverse: CRM provider id → mapping row (→ acme id)."""

    @abstractmethod
    def tam_territories(self, tam_provider_id: str, ctx: str | None = None) -> list:
        """Territory rows aligned to a TAM (for territory validation)."""

    def upsert_mapping(
        self,
        entity_type: str,
        acme_id: str,
        provider_id: str,
        provider_name: str | None = None,
        tenant: str = "",
    ) -> None:
        """Cache a live-resolved mapping so future lookups skip the CRM round-trip
        (self-heal — see build_prefill's HCP/HCO resolution). No-op by default;
        override only if the resolver backs a writable store."""

    def search_reps(
        self, query: str, tenant: str = "", limit: int = 20
    ) -> list[dict[str, str]]:
        """Type-ahead search of reps (Users) by name → ``[{value, label}]`` where
        value is the rep's CRM User id. Default: empty (adapters override)."""
        return []

    def search_hcps(
        self, query: str, tenant: str = "", limit: int = 25
    ) -> list[dict[str, str]]:
        """Type-ahead search of HCPs by name → ``[{value, label}]`` where value is the
        CRM Account id — for adding an HCP outside the rep's alignment. Default: empty."""
        return []

    def search_hcos(
        self, query: str, tenant: str = "", limit: int = 25
    ) -> list[dict[str, str]]:
        """Type-ahead search of HCOs by name → ``[{value, label}]`` where value is the
        CRM Account id — for adding an HCO outside the rep's alignment. Default: empty."""
        return []

    def products(self, tenant: str = "") -> list[dict[str, str]]:
        """All PRODUCT mappings (tenant-wide, every franchise) → ``[{value, label}]``
        where value is the CRM Product id — for name→id lookups, NOT the Detailed
        Products dropdown (that resolves the rep's own Detailing Priority live via
        ``CrmReadsPort.detail_products``). Default: empty."""
        return []
