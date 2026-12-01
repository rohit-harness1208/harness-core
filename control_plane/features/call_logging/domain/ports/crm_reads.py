"""CrmReadsPort — CRM read operations the use-cases depend on.

Implemented by the Crm reads adapter (tenant SOQL builder → client.query →
tenant parser). Returns tenant-neutral data.

Copied from ``integrations/v2/domain/ports/crm_reads.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod
from typing import Any


class CrmReadsPort(ABC):
    @abstractmethod
    async def aligned_hcps(self, hcp_ids: list[str], territory: str) -> set[str]:
        """Subset of ``hcp_ids`` aligned to ``territory`` (by MDM external id)."""

    @abstractmethod
    async def hcps_in_territories(self, territories: list[str]) -> list[dict]:
        """All person-account HCPs aligned to any of ``territories`` (account dropdown)."""

    @abstractmethod
    async def hcos_in_territories(self, territories: list[str]) -> list[dict]:
        """All HCO (non-person) accounts aligned to any of ``territories`` (HCO dropdown)."""

    @abstractmethod
    async def search_hcps(self, query: str, limit: int, offset: int) -> list[dict]:
        """Free-text HCP (Person Account) name search — NOT territory-scoped
        (the point is finding an HCP outside the rep's own alignment).
        Server-side paginated via ``limit``/``offset``."""

    @abstractmethod
    async def search_hcos(self, query: str, limit: int, offset: int) -> list[dict]:
        """Free-text HCO (Business Account) name search — NOT territory-scoped.
        Server-side paginated via ``limit``/``offset``."""

    @abstractmethod
    async def search_calls(self, query: str, limit: int, offset: int) -> list[dict]:
        """Free-text Call2 (call) name search — backs ABS's Joint Interaction
        Number lookup (an MSL's own already-logged call, found by Name). NOT
        scoped to any rep's alignment. Returns ``[{value, label}]``. Server-side
        paginated via ``limit``/``offset``."""

    @abstractmethod
    async def aligned_hcos(self, hco_ids: list[str], territory: str) -> set[str]:
        """Subset of ``hco_ids`` (HCO accounts) aligned to ``territory``."""

    @abstractmethod
    async def account_for_site(self, site_external_id: str) -> dict | None:
        """The account owning a site (by address External_ID): ``{account_id, name, is_hco}``."""

    @abstractmethod
    async def account_by_external_id(
        self, external_id: str, is_hcp: bool
    ) -> dict | None:
        """Single Account by its MDM/external id (``{account_id, name}``, or ``None``
        if unresolvable) — the live fallback when ``external_crm_mappings`` has no
        row for this id yet (see ``build_prefill._resolve_hcp``/``_resolve_hco``)."""

    @abstractmethod
    async def special_activities(self, persona: str | None = None) -> list[dict]:
        """Special-activity picklist options (live, with fallback) for
        ``persona``'s franchise (default: the deployment's franchise)."""

    @abstractmethod
    async def customer_type_options(self, persona: str | None = None) -> list[dict]:
        """Customer Type picklist options (live, with fallback) for ``persona``'s
        franchise. One list serves all five JJ_Customer_Type1..5__c slots — they
        share an identical, RecordType-scoped picklist."""

    @abstractmethod
    async def channel_options(self, persona: str | None = None) -> list[dict]:
        """Call Channel picklist options (live, with fallback) for
        ``persona``'s franchise (default: the deployment's franchise) — this
        field's restricted picklist is franchise/RecordType-scoped, same as
        ``special_activities``."""

    @abstractmethod
    async def site_for_account(self, account_id: str) -> dict[str, Any] | None:
        """Primary address/site for an account, or None."""

    @abstractmethod
    async def addresses_for_account(self, account_id: str) -> list[dict]:
        """All addresses for an account (primary first) — for the address dropdown."""

    @abstractmethod
    async def parent_hcos(
        self, hcp_ids: list[str], persona: str | None = None
    ) -> list[dict]:
        """Parent HCOs for the given HCPs (``{hcp_id, hco_id, hco_name}``),
        scoped to ``persona``'s franchise (default: the deployment's
        franchise)."""

    @abstractmethod
    async def hcps_for_hco(self, hco_account_id: str) -> list[dict]:
        """Child HCPs of an HCO (``{account_id, name, mdm_id}``) — HCO-first flow."""

    @abstractmethod
    async def affiliated_hcps_for_hco(self, hco_external_id: str) -> list[dict]:
        """HCPs affiliated with the HCO whose External_ID is given, via
        Affiliation_vod__c (``{account_id, name, mdm_id}``), deduped by account."""

    @abstractmethod
    async def account_enrichment(self, account_id: str) -> dict:
        """HCP person-account attrs for prefill (``{salutation, credentials}``)."""

    @abstractmethod
    async def key_messages(
        self, product_ids: list[str], territory_groups: list[str] | None = None
    ) -> dict[str, list[dict]]:
        """Active detailing key messages per product (``{product_id: [{value,label}]}``).

        ``territory_groups`` scopes to the rep's own franchise/territory sharing
        group (see ``key_messages_soql`` for why) — omit for the unscoped set."""

    @abstractmethod
    async def discussion_field_options(
        self, field: str, product_ids: list[str], persona: str | None = None
    ) -> dict[str, list[dict]]:
        """Per-product options for a Product Discussion dependent picklist
        (``field``: ``"discussion_topics"`` | ``"resources"`` | ``"indication"``)
        — ``{product_id:
        [{value, label}]}``. Empty dict for an unrecognized ``field``."""

    @abstractmethod
    async def detail_products(self, owner_id: str) -> list[dict]:
        """The rep's own Detailing Priority (``[{value, label}]``) — ``owner_id`` is
        their Crm User Id, not their email. Live per-rep, not a shared catalog."""

    @abstractmethod
    async def call_prompt_context(self, call_id: str) -> dict | None:
        """Minimal who/where/when for a single Call2 by Id — primes the post-call
        assistant's system prompt for a call the rep started from the calendar.
        None if the call wasn't found."""

    @abstractmethod
    async def addresses_for_accounts(
        self, account_ids: list[str]
    ) -> dict[str, dict[str, str]]:
        """Batched ``{account_id: {city, state, zip}}`` lookup — the real
        city/state/zip source for HCP/HCO accounts (Account.PersonMailingCity/
        BillingCity are never populated; see ``addresses_for_accounts_soql`` in
        the tenant's ``reads.py``). ``zip`` is only present when populated.
        Accounts with no address row are absent from the result."""

    @abstractmethod
    async def specialties_for_accounts(self, account_ids: list[str]) -> dict[str, str]:
        """Batched ``{account_id: specialty}`` lookup for Person Accounts (HCP)
        — used by the DB-fuzzy-search path, whose base rows come from
        external_crm_mappings (no specialty column) rather than a live Account
        query. Accounts with no specialty are absent from the result."""

    @abstractmethod
    async def territories_for_user(self, username: str) -> list[str]:
        """Territory names a rep is actively assigned to, read live from the
        CRM. The seeded TAM_TERRITORY mapping is the primary source (far
        cheaper); this is the self-heal fallback for an uncovered rep."""

    @abstractmethod
    async def account_levels_for_accounts(
        self, account_ids: list[str]
    ) -> dict[str, dict[str, str]]:
        """Batched ``{account_id: {account_level, account_level_code}}`` lookup
        for the OPAL L1-L5 hierarchy tag — the HCO-side counterpart to
        ``specialties_for_accounts``, same reason: the DB-fuzzy-search path's
        base rows come from external_crm_mappings, which has no level column.
        ``account_level`` is the raw CRM picklist value, ``account_level_code``
        the bare ``L1``..``L5``. Accounts with no level are absent from the
        result. Person Accounts (HCP) are never tagged, so callers only pass
        HCO ids."""

    @abstractmethod
    async def materials(self, product_name: str) -> list[dict]:
        """MSL Medical Discussion's Materials options for a given product NAME
        (not Id — Materials is a dependent picklist controlled by the product's
        denormalized name field, not its lookup Id)."""

    @abstractmethod
    async def product_strategies(
        self, product_ids: list[str], discussion_type: str | None = None
    ) -> dict[str, list[dict]]:
        """MSL Medical Discussion's Category options per product
        (``{product_id: [{value, label}]}``) — a lookup filtered by product.
        ``discussion_type`` ("proactive"/"proactive_mun"/"reactive") additionally
        scopes to the right side of the Company-Initiative-vs-disease-state split.
        Falls back to a static offline list on any error (e.g. our integration
        user not yet granted read access — see reads.py)."""

    @abstractmethod
    async def product_tactics(self, category_ids: list[str]) -> dict[str, list[dict]]:
        """MSL Medical Discussion's Topic options per category
        (``{category_id: [{value, label}]}``) — cascades from Category. Falls
        back to a static offline list on any error, same as product_strategies."""
