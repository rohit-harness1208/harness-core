"""
External CRM Mapping repository: read mappings from PostgreSQL (sync).

Used by services that need to map between acme entities and external CRM provider IDs.
Replaces direct DynamoDB queries to EXTERNAL_CRM_MAPPING_TABLE.

Copied from ``libs/database/external_crm_mapping_repository.py``. Changes: the
functions are methods of ``ExternalCrmMappingRepository``, which takes the
caller's ``Session``; ``upsert_mapping`` runs in a savepoint and never commits.
Queries unchanged; the model is ``database/models/call_logging``. A tenant
not given is the deployment's (``tenant_key()``), not a fixed client name.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from control_plane.database.models.call_logging import ExternalCrmMapping
from control_plane.tenancy import tenant_key


def _mapping_to_dict(mapping: ExternalCrmMapping) -> dict[str, Any]:
    """Convert ExternalCrmMapping model to dictionary."""
    return {
        "id": str(mapping.id),
        "type": mapping.type,
        "acme_id": mapping.acme_id,
        "provider": mapping.provider,
        "provider_id": mapping.provider_id,
        "provider_value": mapping.provider_value,
        "provider_name": mapping.provider_name,
        "tenant": mapping.tenant,
        "created_at": mapping.created_at.isoformat() if mapping.created_at else None,
        "updated_at": mapping.updated_at.isoformat() if mapping.updated_at else None,
    }


class ExternalCrmMappingRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_mapping_by_type_and_acme_id(
        self,
        entity_type: str,
        acme_id: str,
        provider: str = "crm-salesforce",
        tenant: Optional[str] = None,
    ) -> dict[str, Any] | None:
        """
        Get external CRM mapping by entity type and acme_id.

        This replaces DynamoDB queries like:
            entity_key = f"{entity_type}#{acme_id}"
            response = mapping_table.get_item(Key={"id": entity_key})

        Args:
            entity_type: Entity type (TAM, HCP, HCO, SITE, TAM_TERRITORY, etc.)
            acme_id: acme entity ID (unix_id, mdm_id, corp_id, site_id, etc.)
            provider: External CRM provider (default: "crm-salesforce")
            tenant: Optional tenant scope; when set, only a row for that tenant matches
                (the uniqueness key is (type, acme_id, provider), so leaving this
                None preserves the legacy tenant-agnostic lookup).

        Returns:
            Mapping dictionary or None if not found
        """
        if not entity_type or not acme_id:
            return None

        session = self._session
        stmt = select(ExternalCrmMapping).where(
            ExternalCrmMapping.type == entity_type,
            ExternalCrmMapping.acme_id == acme_id,
            ExternalCrmMapping.provider == provider,
        )
        if tenant:
            stmt = stmt.where(ExternalCrmMapping.tenant == tenant)
        result = session.execute(stmt)
        mapping = result.scalar_one_or_none()

        if mapping:
            return _mapping_to_dict(mapping)
        return None

    def upsert_mapping(
        self,
        entity_type: str,
        acme_id: str,
        provider_id: str,
        provider_name: Optional[str] = None,
        provider: str = "crm-salesforce",
        tenant: Optional[str] = None,
    ) -> None:
        """Cache a resolved provider_id so future lookups skip the live CRM round-trip.

        Self-heal path for record-type-id resolvers (e.g. special_activities'/
        materials' RecordType Id lookups): when a live fallback query succeeds
        because no mapping row exists yet, this writes the result back so the next
        call hits get_mapping_by_type_and_acme_id instead of re-querying the CRM.
        Best-effort — an existing row's provider_value is left untouched (some rows
        key differently, e.g. TAM_TERRITORY's territory name), only provider_id/
        provider_name/updated_at are refreshed.
        """
        if not entity_type or not acme_id or not provider_id:
            return
        now = datetime.now(timezone.utc)
        stmt = insert(ExternalCrmMapping).values(
            id=str(uuid.uuid4()),
            type=entity_type,
            acme_id=acme_id,
            provider=provider,
            provider_id=provider_id,
            provider_value=provider_id,
            provider_name=provider_name,
            tenant=tenant or tenant_key(),
            created_at=now,
            updated_at=now,
        )
        stmt = stmt.on_conflict_do_update(
            constraint="uq_external_crm_mappings_type_acme_provider",
            set_={
                "provider_id": provider_id,
                "provider_name": provider_name,
                "updated_at": now,
            },
        )
        with self._session.begin_nested():
            self._session.execute(stmt)

    def get_mapping_by_provider_id(
        self,
        provider_id: str,
        entity_type: Optional[str] = None,
        provider: str = "crm-salesforce",
    ) -> dict[str, Any] | None:
        """
        Get external CRM mapping by provider ID.

        Args:
            provider_id: External CRM provider entity ID (Crm User ID, Account ID, etc.)
            entity_type: Optional entity type filter (TAM, HCP, HCO, SITE, etc.)
            provider: External CRM provider (default: "crm-salesforce")

        Returns:
            Mapping dictionary or None if not found
        """
        if not provider_id:
            return None

        session = self._session
        stmt = select(ExternalCrmMapping).where(
            ExternalCrmMapping.provider_id == provider_id,
            ExternalCrmMapping.provider == provider,
        )

        if entity_type:
            stmt = stmt.where(ExternalCrmMapping.type == entity_type)

        result = session.execute(stmt)
        mapping = result.scalar_one_or_none()

        if mapping:
            return _mapping_to_dict(mapping)
        return None

    def get_acme_ids_by_provider_id(
        self,
        provider_id: str,
        entity_types: tuple[str, ...],
        provider: str = "crm-salesforce",
    ) -> list[str]:
        """
        Every ``acme_id`` mapped to ``provider_id`` across ``entity_types``,
        ordered by the position of the row's type in ``entity_types``.

        Unlike ``get_mapping_by_provider_id`` this never raises on duplicates: the
        unique key is (type, acme_id, provider), so one CRM account can carry
        several rows (e.g. a real client id plus an ``SF:<sfid>`` stand-in, or both a
        SITE and an HCO row). The caller picks the one it can use.
        """
        if not provider_id or not entity_types:
            return []

        session = self._session
        stmt = select(ExternalCrmMapping.type, ExternalCrmMapping.acme_id).where(
            ExternalCrmMapping.provider_id == provider_id,
            ExternalCrmMapping.provider == provider,
            ExternalCrmMapping.type.in_(entity_types),
        )
        rows = [(t, sid) for t, sid in session.execute(stmt) if sid]
        rows.sort(key=lambda row: entity_types.index(row[0]))
        return [sid for _, sid in rows]

    def get_provider_ids_by_type(
        self,
        provider_ids: List[str],
        entity_type: str,
        provider: str = "crm-salesforce",
    ) -> set[str]:
        """
        Bulk lookup: return the subset of provider_ids that exist in the mappings
        table for the given entity_type.

        Executes a single ``WHERE provider_id IN (...) AND type = ...`` query.

        Args:
            provider_ids: List of external CRM provider IDs to check.
            entity_type: Entity type to filter by (e.g. "SITE", "HCO").
            provider: External CRM provider (default: "crm-salesforce").

        Returns:
            Set of provider_ids that matched.
        """
        if not provider_ids or not entity_type:
            return set()

        session = self._session
        stmt = select(ExternalCrmMapping.provider_id).where(
            ExternalCrmMapping.provider_id.in_(provider_ids),
            ExternalCrmMapping.type == entity_type,
            ExternalCrmMapping.provider == provider,
        )
        result = session.execute(stmt)
        return {row[0] for row in result}

    def search_reps(
        self,
        query: str,
        tenant: Optional[str] = None,
        limit: int = 20,
        provider: str = "crm-salesforce",
    ) -> list[dict[str, str]]:
        """Type-ahead search over REP mappings by name → ``[{value, label}]``.

        ``value`` is the rep's Crm User Id (provider_id), ``label`` the name. Uses a
        case-insensitive ``lower(provider_name) LIKE '%q%'`` (backed by the pg_trgm GIN
        index ``ix_external_crm_mappings_rep_name_trgm``) so it stays fast over the full
        rep set. Empty/blank query → ``[]`` (never dump the whole table)."""
        q = (query or "").strip()
        if not q:
            return []
        session = self._session
        stmt = (
            select(
                ExternalCrmMapping.provider_id,
                ExternalCrmMapping.provider_name,
            )
            .where(
                ExternalCrmMapping.type == "REP",
                ExternalCrmMapping.provider == provider,
                ExternalCrmMapping.tenant == (tenant or tenant_key()),
                func.lower(ExternalCrmMapping.provider_name).like(f"%{q.lower()}%"),
            )
            .order_by(ExternalCrmMapping.provider_name)
            .limit(max(1, min(limit, 50)))
        )
        return [
            {"value": pid, "label": name} for pid, name in session.execute(stmt) if pid
        ]

    def _search_accounts_by_type(
        self,
        mapping_type: str,
        query: str,
        tenant: Optional[str] = None,
        limit: int = 25,
        provider: str = "crm-salesforce",
    ) -> list[dict[str, str]]:
        """Type-ahead over HCP/HCO account mappings by name → ``[{value, label}]``, where
        ``value`` is the Crm Account Id (provider_id) — the id the form + composite
        write. Case-insensitive substring match; blank query → ``[]`` (never dump the
        table). Backs "add an account outside my alignment"."""
        q = (query or "").strip()
        if not q:
            return []
        session = self._session
        stmt = (
            select(
                ExternalCrmMapping.provider_id,
                ExternalCrmMapping.provider_name,
            )
            .where(
                ExternalCrmMapping.type == mapping_type,
                ExternalCrmMapping.provider == provider,
                ExternalCrmMapping.tenant == (tenant or tenant_key()),
                func.lower(ExternalCrmMapping.provider_name).like(f"%{q.lower()}%"),
            )
            .order_by(ExternalCrmMapping.provider_name)
            .limit(max(1, min(limit, 50)))
        )
        return [
            {"value": pid, "label": name} for pid, name in session.execute(stmt) if pid
        ]

    def search_hcps(
        self, query: str, tenant: Optional[str] = None, limit: int = 25
    ) -> list[dict[str, str]]:
        """Type-ahead over HCP mappings (Person Accounts) by name."""
        return self._search_accounts_by_type("HCP", query, tenant=tenant, limit=limit)

    def search_hcos(
        self, query: str, tenant: Optional[str] = None, limit: int = 25
    ) -> list[dict[str, str]]:
        """Type-ahead over HCO mappings (Org Accounts) by name."""
        return self._search_accounts_by_type("HCO", query, tenant=tenant, limit=limit)

    def search_accounts_by_type_fuzzy(
        self,
        mapping_type: str,
        query: str,
        tenant: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
        provider: str = "crm-salesforce",
        exclude_acme_ids: Optional[list[str]] = None,
        offset: Optional[int] = None,
    ) -> tuple[list[dict[str, str]], bool]:
        """Fuzzy (pg_trgm similarity + substring), paginated type-ahead over HCP/
        HCO account mappings by name — the DB-sourced counterpart to
        ``CrmReadsAdapter.search_hcps``/``search_hcos``'s live-SOQL free-text
        search. Returns ``([{acme_id, provider_id, provider_name}], has_more)``
        for the requested page; the caller live-enriches city/state/specialty for
        just that page (see ``alignments_v2.py``'s ``_live_db_accounts``) — this
        function never touches Crm.

        Uses the SAME GIN trigram index (migration hcp_hco_name_trgm_001) that
        backs ``_search_accounts_by_type``'s substring LIKE — so a typo/reordered-
        word query still matches, not just an exact substring. Deliberately does
        NOT use the shared ``fuzzy_search.fuzzy_where()`` helper for its WHERE
        clause: that helper's similarity branch is ``similarity(col, :q) >=
        :threshold`` — a plain function call, which Postgres can't match to the
        GIN index, so it's OR'd with an index-eligible LIKE branch that still
        forces a full sequential scan of the whole OR expression. Confirmed live
        in QA: 8-26s per search on ~571K HCP rows (worse for SHORTER queries,
        which is exactly the sequential-scan signature — more candidate rows to
        score one-by-one). This function builds its own WHERE clause using
        pg_trgm's ``%`` operator instead — defined by pg_trgm itself as
        ``similarity(a, b) > pg_trgm.similarity_threshold`` (strictly greater
        than), so setting that GUC to our own ``TRGM_SIMILARITY_THRESHOLD`` first
        makes ``%`` match the same rows as the old check for every practical
        query, just index-eligible (same GIN index the LIKE branch already uses).
        One narrow boundary difference: the old check was ``>= :threshold``
        (inclusive), so a row whose similarity is an exact tie with the threshold
        matched before and no longer does — confirmed live (a real Postgres
        session, not the mocked one these unit tests use) that this tie case is
        real: setting the threshold to the exact output of ``similarity(a, b)``
        makes ``%`` false but the old ``>=`` check true. Requires an exact float
        tie to trigger, which live UAT1 verification never hit in practice.
        ``fuzzy_where()``'s other 6+ call sites (a client's HCP directory provider,
        structured_data queries) are untouched — likely the same latent bug, but
        a separate, larger-scoped fix.

        A blank query is NOT a no-op here: it lists the entity_type's mappings
        plain-alphabetically (no fuzzy filter, no territory scope) — the browse/
        default-page behavior for the live-alignments route, since that route
        dropped rep-territory scoping entirely (a rep can browse or search the
        whole tenant-wide directory either way now).

        ``has_more`` is True when a full page came back (fetches ``page_size + 1``
        rows to detect this without a separate ``COUNT()``).

        ``exclude_acme_ids`` drops rows the caller has already emitted from a
        different source — the live-alignments route prepends the rep's own
        territory accounts (read from Salesforce) and uses this to keep them from
        appearing a second time in the tail. Passed as a single array parameter
        (``<> ALL``), so a rep with a few thousand territory accounts stays one
        bind rather than a few thousand.

        ``offset`` overrides the ``page``-derived offset. Needed by that same
        caller: once N territory rows are prepended, the tail's own offset is no
        longer ``(page - 1) * page_size``."""
        from sqlalchemy import text

        from control_plane.database.fuzzy_search import (
            TRGM_SIMILARITY_THRESHOLD,
            fuzzy_params,
            fuzzy_score,
        )

        q = (query or "").strip()
        page_size = max(1, min(page_size, 50))
        effective_offset = (
            max(0, offset) if offset is not None else max(0, (page - 1) * page_size)
        )
        params: dict[str, Any] = {
            "mapping_type": mapping_type,
            "provider": provider,
            "tenant": tenant or tenant_key(),
            "fetch_limit": page_size + 1,
            "offset": effective_offset,
        }
        excluded = [s for s in (exclude_acme_ids or []) if s]
        exclude_where = ""
        if excluded:
            exclude_where = "AND acme_id <> ALL(:excluded) "
            params["excluded"] = excluded
        if q:
            # lower(provider_name) % :q is pg_trgm's own index-accelerated
            # operator (see this function's docstring) — NOT fuzzy_where(), whose
            # similarity()>=:threshold branch defeats the GIN index.
            where_fuzzy = (
                "(lower(provider_name) LIKE :substr OR lower(provider_name) % :q)"
            )
            score_expr = fuzzy_score("provider_name", [])
            extra_where = f"AND {where_fuzzy} "
            order_by = f"{score_expr} DESC, provider_name ASC"
            # threshold is set via the separate SET LOCAL below, not a bind here.
            params.update(
                {k: v for k, v in fuzzy_params(q).items() if k != "threshold"}
            )
        else:
            extra_where = ""
            order_by = "provider_name ASC"
        sql = (
            "SELECT acme_id, provider_id, provider_name "
            "FROM external_crm_mappings "
            "WHERE type = :mapping_type AND provider = :provider AND tenant = :tenant "
            f"{extra_where}"
            f"{exclude_where}"
            f"ORDER BY {order_by} "
            "LIMIT :fetch_limit OFFSET :offset"
        )
        session = self._session
        if q:
            # % reads its threshold from this GUC, not an inline parameter —
            # SET LOCAL scopes it to this transaction only, so it can never
            # leak onto another query sharing a pooled connection.
            session.execute(
                text("SET LOCAL pg_trgm.similarity_threshold = :threshold"),
                {"threshold": TRGM_SIMILARITY_THRESHOLD},
            )
        rows = session.execute(text(sql), params).mappings().all()
        has_more = len(rows) > page_size
        return [
            {
                "acme_id": r["acme_id"],
                "provider_id": r["provider_id"],
                "provider_name": r["provider_name"],
            }
            for r in rows[:page_size]
            if r["acme_id"] and r["provider_id"]
        ], has_more

    def get_products(
        self, tenant: Optional[str] = None, provider: str = "crm-salesforce"
    ) -> list[dict[str, str]]:
        """All PRODUCT mappings → ``[{value, label}]``, where ``value`` is the Crm
        Product Id. NOTE: this is a flat, tenant-wide list spanning every franchise —
        NOT what the Detailed Products dropdown should use for a multi-franchise
        tenant (e.g. one client's oncology: bladder/lung/heme). The dropdown resolves the rep's
        own Detailing Priority live instead (``CrmReadsPort.detail_products`` /
        ``my_setup_products_soql``, scoped by the rep's own Crm User Id) — this
        function is kept for name→id lookups that are genuinely tenant-wide."""
        session = self._session
        stmt = (
            select(
                ExternalCrmMapping.provider_id,
                ExternalCrmMapping.provider_name,
            )
            .where(
                ExternalCrmMapping.type == "PRODUCT",
                ExternalCrmMapping.provider == provider,
                ExternalCrmMapping.tenant == (tenant or tenant_key()),
            )
            .order_by(ExternalCrmMapping.provider_name)
        )
        return [
            {"value": pid, "label": name} for pid, name in session.execute(stmt) if pid
        ]

    def get_hcp_name_from_mdm_id(self, hcp_mdm_id: str) -> str:
        """
        Get HCP name from mdm_id using the mapping table.

        This is a convenience method for the common use case of getting HCP names.

        Args:
            hcp_mdm_id: HCP MDM ID

        Returns:
            HCP name or empty string if not found
        """
        if not hcp_mdm_id or hcp_mdm_id.strip() == "":
            return ""

        mapping = self.get_mapping_by_type_and_acme_id("HCP", hcp_mdm_id)
        if mapping and mapping.get("provider") == "crm-salesforce":
            return mapping.get("provider_name", "")

        return ""

    def get_hco_name_from_corp_id(self, hco_corp_id: str) -> str:
        """
        Get HCO name from corp_id using the mapping table.

        This is a convenience method for the common use case of getting HCO names.

        Args:
            hco_corp_id: HCO Corp ID

        Returns:
            HCO name or empty string if not found
        """
        if not hco_corp_id or hco_corp_id.strip() == "":
            return ""

        mapping = self.get_mapping_by_type_and_acme_id("HCO", hco_corp_id)
        if mapping and mapping.get("provider") == "crm-salesforce":
            return mapping.get("provider_name", "")

        return ""

    def get_tam_territories(
        self,
        tam_provider_id: str,
        ctx: Optional[str],
        territory_mapping_type: str = "TAM_TERRITORY",
    ) -> list[dict[str, Any]]:
        """
        ex: tam_provider_id is NOT equal to cbridgem
        Get all territories for a TAM by their Crm User ID (provider_id).

        TAM_TERRITORY mappings use:
        - acme_id: TAM's Crm User ID (so we can query by TAM)
        - provider_id: Territory ID
        - provider_name: Territory name

        Args:
            tam_provider_id: TAM's Crm User ID

        Returns:
            List of territory mapping dictionaries
        """
        if not tam_provider_id:
            return []

        session = self._session
        stmt = select(ExternalCrmMapping).where(
            ExternalCrmMapping.type == territory_mapping_type,
            ExternalCrmMapping.acme_id == tam_provider_id,
            ExternalCrmMapping.provider == "crm-salesforce",
        )
        result = session.execute(stmt)
        mappings = result.scalars().all()

        return [_mapping_to_dict(mapping) for mapping in mappings]
