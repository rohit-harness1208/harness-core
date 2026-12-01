"""CrmReadsAdapter — CrmReadsPort via tenant SOQL builders + the CRM client.

Runs the tenant-owned read queries (``tenant_configs/<tenant>/crm_v2/reads.py``)
through the client and parses with the same module. Tenant reads stay tenant-owned;
the client is the shared transport port.

Copied from ``integrations/v2/adapters/crm/reads_adapter.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

import asyncio
import time

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_reads import CrmReadsPort
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack

logger = get_logger(__name__)


class CrmReadsAdapter(CrmReadsPort):
    def __init__(self, tenant: str, client: CrmClientPort):
        self._tenant = (tenant or "").strip().lower()
        self._reads = crm_v2_pack(self._tenant).reads()
        self._client = client

    async def aligned_hcps(self, hcp_ids: list[str], territory: str) -> set[str]:
        if not hcp_ids or not territory:
            return set()
        records = await self._client.query(
            self._reads.aligned_hcps_soql(hcp_ids, territory)
        )
        return self._reads.parse_aligned_hcps(records)

    async def site_for_account(self, account_id: str):
        if not account_id:
            return None
        records = await self._client.query(self._reads.primary_address_soql(account_id))
        return self._reads.parse_address(records)

    async def addresses_for_account(self, account_id: str) -> list[dict]:
        if not account_id:
            return []
        records = await self._client.query(self._reads.addresses_soql(account_id))
        return self._reads.parse_addresses(records)

    async def hcps_in_territories(self, territories: list[str]) -> list[dict]:
        if not territories:
            return []
        records = await self._client.query(self._reads.territory_hcps_soql(territories))
        return await self._with_address_enrichment(
            self._reads.parse_territory_hcps(records)
        )

    async def hcos_in_territories(self, territories: list[str]) -> list[dict]:
        if not territories:
            return []
        records = await self._client.query(self._reads.territory_hcos_soql(territories))
        return await self._with_address_enrichment(
            self._reads.parse_territory_hcos(records)
        )

    # addresses_for_accounts was previously only ever called with a small,
    # page-bounded batch (<=100, from /v2/alignments/live). A rep's aligned
    # territory list can run into the hundreds (or, org-wide, thousands) of
    # accounts — passing all of them in one SOQL `IN (...)` risks exceeding
    # Salesforce/proxy URL length limits, so we chunk. But chunking alone still
    # left an unbounded number of SERIAL round-trips for a huge territory (one
    # rep's list, awaited one batch at a time, no cap) — fixed by (a) capping
    # the total accounts enriched, so worst-case round-trips are bounded no
    # matter how large the territory, and (b) running the (now-bounded) batches
    # CONCURRENTLY under a semaphore instead of serially, so latency is close to
    # one batch's round-trip rather than N of them stacked.
    _ADDRESS_ENRICHMENT_BATCH_SIZE = 100
    # 500 accounts (5 batches, 2 concurrency-bounded waves at concurrency=3)
    # covers real territories with headroom — live-checked against ClientA's
    # UAT1 org, the single largest real territory had ~391 accounts, so a
    # cap of exactly that (or just under, e.g. 300) would leave reps in the
    # biggest territories with un-enriched accounts, hitting the people most
    # likely to see duplicate names — the bug this whole change fixes. The
    # semaphore below already bounds the burst regardless of this cap, so
    # raising it costs little.
    _MAX_ADDRESS_ENRICHMENT_ACCOUNTS = 500
    _ADDRESS_ENRICHMENT_CONCURRENCY = 3

    async def _with_address_enrichment(self, parsed: list[dict]) -> list[dict]:
        """Overlay real city/state (+ street) from Address_vod__c (via
        addresses_for_accounts, batched) onto each account dict — Account.Billing*/
        PersonMailing* have been confirmed live-blank across real aligned HCP/HCO
        accounts, so those fields alone can't disambiguate same-named accounts in
        the dropdown. Best-effort per batch: a failed (logged) batch just means no
        subtitle for its accounts, never a broken list. Accounts beyond
        ``_MAX_ADDRESS_ENRICHMENT_ACCOUNTS`` simply don't get enriched either —
        same graceful "no subtitle" degradation, not an error."""
        account_ids = [p["account_id"] for p in parsed if p.get("account_id")]
        if not account_ids:
            return parsed
        if len(account_ids) > self._MAX_ADDRESS_ENRICHMENT_ACCOUNTS:
            logger.warning(
                "[crm] Address enrichment capped at %d of %d accounts (tenant=%s)",
                self._MAX_ADDRESS_ENRICHMENT_ACCOUNTS,
                len(account_ids),
                self._tenant,
            )
            account_ids = account_ids[: self._MAX_ADDRESS_ENRICHMENT_ACCOUNTS]

        batch_size = self._ADDRESS_ENRICHMENT_BATCH_SIZE
        batches = [
            account_ids[i : i + batch_size]
            for i in range(0, len(account_ids), batch_size)
        ]
        semaphore = asyncio.Semaphore(self._ADDRESS_ENRICHMENT_CONCURRENCY)

        async def _fetch_batch(batch: list[str]) -> dict:
            started = time.perf_counter()
            async with semaphore:
                queued_for = time.perf_counter() - started
                try:
                    result = await self.addresses_for_accounts(batch)
                    logger.info(
                        "[crm.address_enrichment] batch of %d accounts "
                        "duration=%.3fs (queued behind semaphore for %.3fs) "
                        "(tenant=%s)",
                        len(batch),
                        time.perf_counter() - started,
                        queued_for,
                        self._tenant,
                    )
                    return result
                except Exception:
                    logger.warning(
                        "[crm] Address enrichment batch of %d accounts failed "
                        "(tenant=%s, duration=%.3fs)",
                        len(batch),
                        self._tenant,
                        time.perf_counter() - started,
                        exc_info=True,
                    )
                    return {}

        enrichment_start = time.perf_counter()
        batch_results = await asyncio.gather(*(_fetch_batch(b) for b in batches))
        logger.info(
            "[crm.address_enrichment] TOTAL %d batches, %d accounts, "
            "duration=%.3fs (tenant=%s)",
            len(batches),
            len(account_ids),
            time.perf_counter() - enrichment_start,
            self._tenant,
        )
        addresses: dict[str, dict] = {}
        for result in batch_results:
            addresses.update(result)

        for p in parsed:
            addr = addresses.get(p.get("account_id"))
            if addr:
                if addr.get("street"):
                    p["street"] = addr["street"]
                if addr.get("zip"):
                    p["zip"] = addr["zip"]
                p["city"] = addr.get("city") or p.get("city")
                p["state"] = addr.get("state") or p.get("state")
        return parsed

    async def search_hcps(self, query: str, limit: int, offset: int) -> list[dict]:
        if not (query or "").strip():
            return []
        records = await self._client.query(
            self._reads.search_hcps_soql(query, limit, offset)
        )
        return self._reads.parse_search_hcps(records)

    async def search_hcos(self, query: str, limit: int, offset: int) -> list[dict]:
        if not (query or "").strip():
            return []
        records = await self._client.query(
            self._reads.search_hcos_soql(query, limit, offset)
        )
        return self._reads.parse_search_hcos(records)

    #: Digits a rep must type before a Joint Interaction search is worth a CRM
    #: round-trip. The search anchors on Call2.Name's "C" auto-number prefix
    #: (see reads.search_calls_soql), so ALL selectivity comes from the digits
    #: typed — the "C" itself matches every row. Measured live against
    #: janssen--uat1, 2026-10-04 (~12M rows): C0% 9.2s, C08% 4.2s, C081% 1.1s,
    #: C0812% 0.47s, and flat from there. The cliff is between 3 and 4.
    JOINT_INTERACTION_MIN_QUERY = 4

    async def search_calls(self, query: str, limit: int, offset: int) -> list[dict]:
        # Normalize first so a typed leading "C" doesn't buy its way past the
        # threshold — "C081" is 4 characters but only 3 digits of selectivity.
        normalized = self._reads.normalize_call_name_query(query)
        if len(normalized) < self.JOINT_INTERACTION_MIN_QUERY:
            return []  # too short to be selective — don't scan 12M rows
        records = await self._client.query(
            self._reads.search_calls_soql(normalized, limit, offset)
        )
        return self._reads.parse_search_calls(records)

    async def aligned_hcos(self, hco_ids: list[str], territory: str) -> set[str]:
        if not hco_ids or not territory:
            return set()
        records = await self._client.query(
            self._reads.aligned_hcos_soql(hco_ids, territory)
        )
        return self._reads.parse_aligned_hcos(records)

    async def parent_hcos(
        self, hcp_ids: list[str], persona: str | None = None
    ) -> list[dict]:
        """Real "Location" candidates for HCP(s) — the HCP's primary franchise
        org (a direct Account field; see reads.py for the live verification +
        the flagged assumption). ``persona`` scopes which franchise's org
        field to use (default: the deployment's franchise) — see
        ``reads.franchise_for_persona``.

        Was also meant to union in the HCP's Affiliation_vod__c "Affiliated
        With" rows, but the integration user has confirmed-not-granted read
        access to that object (a live query 400s with "sObject type
        'Affiliation_vod__c' is not supported") — every call burned ~7s of
        http_helper retries (1s+2s+4s backoff) before silently dropping the
        result anyway. Skipped outright now instead of live-querying a call
        that can never succeed; re-enable (call affiliated_hcos_soql /
        parse_affiliated_hcos, still defined in reads.py) once that access is
        actually granted."""
        if not hcp_ids:
            return []
        by_id: dict[str, dict] = {}
        field = self._reads.primary_franchise_field(
            self._reads.franchise_for_persona(persona)
        )
        if field:
            records = await self._client.query(
                self._reads.primary_franchise_org_soql(hcp_ids, field)
            )
            for hco in self._reads.parse_primary_franchise_org(records, field):
                by_id[hco["hco_id"]] = hco
        # try:
        #     records = await self._client.query(
        #         self._reads.affiliated_hcos_soql(hcp_ids)
        #     )
        # except Exception:
        #     records = []
        # for hco in self._reads.parse_affiliated_hcos(records):
        #     by_id.setdefault(hco["hco_id"], hco)
        return list(by_id.values())

    async def hcps_for_hco(self, hco_account_id: str) -> list[dict]:
        if not hco_account_id:
            return []
        records = await self._client.query(
            self._reads.hcps_for_hco_soql(hco_account_id)
        )
        return self._reads.parse_hcps_for_hco(records)

    async def affiliated_hcps_for_hco(self, hco_external_id: str) -> list[dict]:
        """HCPs linked to this HCO by Affiliation_vod__c (any role)."""
        if not hco_external_id:
            return []
        records = await self._client.query(
            self._reads.hcps_affiliated_with_hco_soql(hco_external_id)
        )
        return self._reads.parse_hcps_affiliated_with_hco(records)

    async def account_for_site(self, site_external_id: str) -> dict | None:
        if not site_external_id:
            return None
        records = await self._client.query(
            self._reads.account_for_site_soql(site_external_id)
        )
        return self._reads.parse_account_for_site(records)

    async def account_by_external_id(
        self, external_id: str, is_hcp: bool
    ) -> dict | None:
        if not external_id:
            return None
        records = await self._client.query(
            self._reads.account_by_external_id_soql(external_id, is_hcp)
        )
        return self._reads.parse_account_by_external_id(records)

    async def special_activities(self, persona: str | None = None) -> list[dict]:
        franchise = self._reads.franchise_for_persona(persona)
        ref = self._reads.special_activity_ref(franchise)
        record_type_id = await self._resolve_record_type_id(ref)
        if not record_type_id:
            # No mapping row and no live fallback resolved one either — skip the
            # picklist fetch and serve the offline franchise fallback rather than
            # call with a null Id.
            return self._reads.default_special_activities(franchise)
        try:
            response = await self._client.picklist_values(
                ref["object_type"], record_type_id, ref["field"]
            )
        except Exception:
            return self._reads.default_special_activities(
                franchise
            )  # best-effort: offline fallback
        return self._reads.parse_special_activities(response, franchise)

    async def channel_options(self, persona: str | None = None) -> list[dict]:
        franchise = self._reads.franchise_for_persona(persona)
        ref = self._reads.channel_ref(franchise)
        record_type_id = await self._resolve_record_type_id(ref)
        if not record_type_id:
            return self._reads.default_channel_options(franchise)
        try:
            response = await self._client.picklist_values(
                ref["object_type"], record_type_id, ref["field"]
            )
        except Exception:
            return self._reads.default_channel_options(
                franchise
            )  # best-effort: offline fallback
        return self._reads.parse_channel_options(response, franchise)

    async def customer_type_options(self, persona: str | None = None) -> list[dict]:
        franchise = self._reads.franchise_for_persona(persona)
        ref = self._reads.customer_type_ref(franchise)
        record_type_id = await self._resolve_record_type_id(ref)
        if not record_type_id:
            return self._reads.default_customer_type_options(franchise)
        try:
            response = await self._client.picklist_values(
                ref["object_type"], record_type_id, ref["field"]
            )
        except Exception:
            return self._reads.default_customer_type_options(
                franchise
            )  # best-effort: offline fallback
        return self._reads.parse_customer_type_options(response, franchise)

    async def _resolve_record_type_id(self, ref: dict) -> str | None:
        """Resolve the picklist's controlling record-type Id from the CRM mapping
        (per-org, seeded in external_crm_mappings, tenant-scoped) — self-healing:
        a cache miss falls back to ``ref["live_fallback_soql"]`` (a SOQL string
        against RecordType) and, if that resolves an Id, writes it back into
        external_crm_mappings so the next call skips the live query entirely.

        The Salesforce record-type Id differs per org (sandbox/qa/prod), so this
        mapping row is the source of truth once seeded. Returns None only when
        neither the mapping nor the live fallback resolve an Id — the caller then
        serves its offline fallback.
        """
        mapping_ref = ref.get("record_type_mapping")
        if not mapping_ref:
            return None
        from control_plane.features.call_logging.services.stores import (
            external_crm_mappings as repo,
        )

        try:
            mapping = repo.get_mapping_by_type_and_acme_id(
                entity_type=mapping_ref["type"],
                acme_id=mapping_ref["acme_id"],
                provider="crm-salesforce",
                tenant=self._tenant or None,
            )
            if mapping and mapping.get("provider_id"):
                return mapping["provider_id"]
        except Exception:
            pass  # mapping lookup itself failed → try the live fallback below

        live_fallback_soql = ref.get("live_fallback_soql")
        if not live_fallback_soql:
            return None
        try:
            rows = await self._client.query(live_fallback_soql)
            record_type_id = (rows or [{}])[0].get("Id") if rows else None
        except Exception:
            return None
        if record_type_id:
            try:
                repo.upsert_mapping(
                    entity_type=mapping_ref["type"],
                    acme_id=mapping_ref["acme_id"],
                    provider_id=record_type_id,
                    provider_name=mapping_ref.get("acme_id"),
                    tenant=self._tenant,
                )
            except Exception:
                pass  # caching is best-effort — the resolved Id is still usable
        return record_type_id

    async def account_enrichment(self, account_id: str) -> dict:
        if not account_id:
            return {}
        records = await self._client.query(
            self._reads.account_enrichment_soql(account_id)
        )
        return self._reads.parse_account_enrichment(records)

    async def key_messages(
        self, product_ids: list[str], territory_groups: list[str] | None = None
    ) -> dict[str, list[dict]]:
        if not product_ids:
            return {}
        try:
            records = await self._client.query(
                self._reads.key_messages_soql(product_ids, territory_groups)
            )
        except Exception as e:
            # An org that hides Custom_Reaction_vod__c from our integration user
            # rejects the whole query — retry without it so key messages still
            # load (with the standard Reaction list) instead of none at all.
            field = getattr(self._reads, "CUSTOM_REACTION_FIELD", "")
            if not field or field not in str(e):
                raise
            logger.warning(
                "[reads] %s unreadable, loading key messages without it: %s",
                field,
                e,
            )
            records = await self._client.query(
                self._reads.key_messages_soql(
                    product_ids, territory_groups, include_custom_reactions=False
                )
            )
        return self._reads.parse_key_messages(records)

    async def discussion_field_options(
        self, field: str, product_ids: list[str], persona: str | None = None
    ) -> dict[str, list[dict]]:
        """``persona`` is accepted (unused) only to keep this method's shape
        identical to the port's other options methods / the generic Action
        dispatch that calls it — discussion_field_ref always resolves
        Salesforce's universal Master record type now, not a persona-scoped
        one (see reads.py's module comment), so there's nothing persona-
        specific left to resolve here."""
        if not product_ids:
            return {}
        ref = self._reads.discussion_field_ref(field)
        if not ref:
            return {}
        name_records = await self._client.query(
            self._reads.product_names_soql(product_ids)
        )
        response = await self._client.picklist_values(
            ref["object_type"], ref["record_type_id"], ref["field"]
        )
        product_names = self._reads.parse_product_names(name_records)
        return self._reads.parse_discussion_field_options(response, product_names)

    async def detail_products(self, owner_id: str) -> list[dict]:
        if not owner_id:
            return []
        records = await self._client.query(self._reads.my_setup_products_soql(owner_id))
        return self._reads.parse_my_setup_products(records)

    async def call_prompt_context(self, call_id: str) -> dict | None:
        if not call_id:
            return None
        records = await self._client.query(
            self._reads.call_prompt_context_soql(call_id)
        )
        return self._reads.parse_call_prompt_context(records, call_id)

    async def addresses_for_accounts(
        self, account_ids: list[str]
    ) -> dict[str, dict[str, str]]:
        if not account_ids:
            return {}
        records = await self._client.query(
            self._reads.addresses_for_accounts_soql(account_ids)
        )
        return self._reads.parse_addresses_for_accounts(records)

    async def specialties_for_accounts(self, account_ids: list[str]) -> dict[str, str]:
        if not account_ids:
            return {}
        records = await self._client.query(
            self._reads.specialty_for_accounts_soql(account_ids)
        )
        return self._reads.parse_specialty_for_accounts(records)

    async def territories_for_user(self, username: str) -> list[str]:
        if not username:
            return []
        records = await self._client.query(
            self._reads.territories_for_user_soql(username)
        )
        return self._reads.parse_territories_for_user(records)

    async def account_levels_for_accounts(
        self, account_ids: list[str]
    ) -> dict[str, dict[str, str]]:
        if not account_ids:
            return {}
        records = await self._client.query(
            self._reads.account_levels_for_accounts_soql(account_ids)
        )
        return self._reads.parse_account_levels_for_accounts(records)

    async def materials(self, product_name: str) -> list[dict]:
        # No live query: see reads.materials_by_product_name's docstring —
        # the real Materials content is Vault-sourced, which this backend
        # doesn't integrate with.
        return self._reads.materials_by_product_name(product_name)

    async def product_strategies(
        self, product_ids: list[str], discussion_type: str | None = None
    ) -> dict[str, list[dict]]:
        if not product_ids:
            return {}
        try:
            records = await self._client.query(
                self._reads.product_strategies_soql(product_ids, discussion_type)
            )
        except Exception:
            # Best-effort, no offline fallback: a static placeholder here would
            # silently show a wrong, incomplete category list (confirmed live —
            # CARVYKTI alone has 15 real categories vs. the old 6-value stub)
            # with no indication anything's missing. Empty means "the field
            # genuinely has no options right now," which the rep can see.
            return {}
        return self._reads.parse_product_strategies(records)

    async def product_tactics(self, category_ids: list[str]) -> dict[str, list[dict]]:
        if not category_ids:
            return {}
        try:
            records = await self._client.query(
                self._reads.product_tactics_soql(category_ids)
            )
        except Exception:
            return {}
        return self._reads.parse_product_tactics(records)
