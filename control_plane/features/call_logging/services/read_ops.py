"""Read use-cases — territory validation, HCO lookup, entity/site value.

Each resolves a connection → client → reads adapter, then delegates to the
CrmReadsPort. Orchestration only; the SOQL + parsing are tenant-owned (reads.py).

Copied from ``integrations/v2/application/read_ops.py``. Changes: imports point
at this feature's copies (and connectors' recorded copies); the rep option's
subtitle in ``attendee_search`` comes from the client's ``CrmV2Pack``
(``rep_option_subtitle``, client packs step 6; asked once per search, with the
tenant stripped and lowercased) instead of one client's text hard-coded for
every client; nothing else changed.
"""

from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort
from control_plane.features.call_logging.domain.ports.crm_reads import CrmReadsPort
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack

logger = get_logger(__name__)

ReadsFactory = Callable[[str, CrmClientPort], CrmReadsPort]
ClientFactory = Callable[[ConnectionConfig], CrmClientPort]


class _ReadUseCase:
    def __init__(
        self,
        config: CrmConfigPort,
        client_factory: ClientFactory,
        reads_factory: ReadsFactory,
    ):
        self._config = config
        self._client_factory = client_factory
        self._reads_factory = reads_factory
        # Per-tenant memoized reads port. `resolve_crm()` builds a fresh use-case
        # instance per request (see `crm.py`'s `_services` / `alignments_v2.py`'s
        # `resolve_crm` calls), so this cache is naturally request-scoped — it never
        # leaks a client/OAuth session across requests. Without it, a single form
        # load that calls `execute()` several times (aligned_hcps, aligned_hcos,
        # detail_products, hcp_addresses, ...) rebuilds a brand-new CrmClientPort
        # (and re-runs the full Salesforce OAuth handshake) on EVERY call, even
        # though each fresh `CrmAuthenticator` starts unauthenticated. Memoizing
        # here means every read within one request reuses the same client and its
        # cached token, matching how `/v2/alignments/live` already reuses
        # `reads_port(tenant)` once across its own multiple reads.
        self._reads_cache: dict[str, CrmReadsPort] = {}

    def _reads(self, tenant: str) -> CrmReadsPort:
        cached = self._reads_cache.get(tenant)
        if cached is not None:
            return cached
        connection = self._config.get_connection(tenant)
        client = self._client_factory(connection)
        reads = self._reads_factory(tenant, client)
        self._reads_cache[tenant] = reads
        return reads


class ValidateTerritory(_ReadUseCase):
    async def validate_hcps(
        self, tenant: str, hcp_ids: list[str], territory: str
    ) -> dict:
        aligned = await self._reads(tenant).aligned_hcps(hcp_ids, territory)
        return {
            "aligned": sorted(aligned),
            "not_aligned": sorted(set(hcp_ids) - aligned),
            "all_aligned": bool(hcp_ids) and set(hcp_ids) <= aligned,
        }


class ValidateHcoTerritory(_ReadUseCase):
    async def validate_hcos(
        self, tenant: str, hco_ids: list[str], territory: str
    ) -> dict:
        aligned = await self._reads(tenant).aligned_hcos(hco_ids, territory)
        return {
            "aligned": sorted(aligned),
            "not_aligned": sorted(set(hco_ids) - aligned),
            "all_aligned": bool(hco_ids) and set(hco_ids) <= aligned,
        }


class HcoLookup(_ReadUseCase):
    async def execute(self, tenant: str, hcp_ids: list[str]) -> dict:
        return {"hcos": await self._reads(tenant).parent_hcos(hcp_ids)}


class GetCrmOptions(_ReadUseCase):
    """CRM-backed dropdown options (``options_source`` fields that need a read).

    All options are resolved live (CRM read or identity DB) — no hardcoded catalog.
    Returns ``[{label, value}]``, except ``key_messages`` which returns a per-product
    map ``{product_id: [{value, label}]}``. ``aligned_hcps`` (the Account dropdown)
    resolves the rep's territory via the identity resolver, then lists that territory's
    HCPs from the CRM.
    """

    _CRM_SOURCES = (
        "parent_hcos",
        "hcp_addresses",
        "aligned_hcps",
        "aligned_hcos",
        "hco_hcps",
        "special_activities",
        "channel_options",  # franchise/RecordType-scoped, same as special_activities
        "reps",
        "hcp_search",  # search the full HCP directory (add outside alignment)
        "hco_search",  # search the full HCO directory (add outside alignment)
        "attendee_search",  # hcp_search + reps merged (MSL's single Attendees field)
        "detail_products",  # the rep's Detailing Priority (DB, not hardcoded catalog)
        "key_messages",  # active detailing KMs per product (live, not catalog)
        "discussion_topics",  # per-product dependent picklist (Product Discussion)
        "resources",  # per-product dependent picklist (Product Discussion)
        "joint_interaction_search",  # ABS-only: search Call2 by Name (live CRM)
        "indication",  # ISD: per-product dependent picklist (Product Discussion)
        "product_strategies",  # MSL Medical Discussion Category, per product
        "product_tactics",  # MSL Medical Discussion Topic, per category (cascades)
        "materials",  # MSL Medical Discussion Materials, per product name
    )

    def __init__(self, config, client_factory, reads_factory, identity_resolver=None):
        super().__init__(config, client_factory, reads_factory)
        self._identity = identity_resolver

    def reads_port(self, tenant: str) -> CrmReadsPort:
        """The wired ``CrmReadsPort`` for ``tenant`` — exposed so callers outside
        this class (e.g. the live-CRM alignments route) can run additional reads
        (like a batched address enrichment) against the exact same connection/
        client this use-case itself uses, without re-deriving the wiring."""
        return self._reads(tenant)

    async def execute(
        self, tenant: str, field: str, params: dict | None = None
    ) -> list[dict]:
        params = params or {}
        # Reps are DB-backed (external_crm_mappings) and identity-resolver-only,
        # not a live CRM read — resolved before any CRM connection.
        if field == "reps":
            if not self._identity:
                return []
            q = params.get("q") or ""
            return self._identity.search_reps(q, tenant, int(params.get("limit") or 20))
        if field == "attendee_search":
            # MSL has one combined Attendees field (no separate Co-Attendees
            # field like OS/FRM) — merge the HCP directory search with the rep
            # search so a rep can add either kind from the same box. request.py
            # splits selections back into hcps vs rep_attendees by looking each
            # value up in external_crm_mappings (HCP vs REP), same as every
            # other id this app resolves — never guessed from the id's shape.
            q = params.get("q") or ""
            limit = int(params.get("limit") or 25)
            # Split the limit between the two searches — the HCP directory's
            # LIKE-per-token match returns EVERY "Nolan"-or-"Ngo" HCP for a
            # two-word query like "nolan ngo", which alone can fill the whole
            # limit and bury an exact rep match at the bottom of the list.
            # Reserve half so a rep is never crowded out by loose HCP matches.
            rep_limit = max(1, limit // 2)
            hcp_limit = limit - rep_limit
            reads = self._reads(tenant)
            hcps = await self._directory_search(
                tenant,
                reads,
                mapping_type="HCP",
                is_hcp=True,
                query=q,
                limit=hcp_limit,
            )
            reps = (
                self._identity.search_reps(q, tenant, rep_limit)
                if self._identity
                else []
            )
            if reps:
                # Once per search, from the client named by the tenant
                # normalised as the CRM adapters normalise it.
                subtitle = crm_v2_pack(
                    (tenant or "").strip().lower()
                ).rep_option_subtitle()
                reps = [{**r, "subtitle": subtitle} for r in reps]
            # Reps first: the rep search is an exact-name LIKE match (precise),
            # while the HCP directory matches per-token (loose) — a two-word
            # query like "nolan ngo" surfaces every HCP named Nolan OR Ngo, so
            # putting HCPs first would still push the one exact rep match
            # halfway down a long, loosely-matched list.
            return reps + hcps
        reads = self._reads(tenant)
        if field in ("hcp_search", "hco_search"):
            # Search the full HCP/HCO directory by name (NOT territory-scoped —
            # "add an account outside my alignment"), live-enriched the same way
            # /v2/alignments/live's _live_db_accounts already is, so a rep sees
            # the SAME identifying info searching here as browsing the aligned
            # default list (_aligned_accounts) or the pre-call "Log a Note"
            # search — not the old bare {label, value} with no location at all.
            return await self._directory_search(
                tenant,
                reads,
                mapping_type="HCP" if field == "hcp_search" else "HCO",
                is_hcp=field == "hcp_search",
                query=params.get("q") or "",
                limit=int(params.get("limit") or 25),
            )
        if field == "detail_products":
            # The rep's own Detailing Priority — live per-rep (My_Setup_Products_vod__c
            # owned by their Crm User Id), matching iConnect exactly. Not a shared
            # catalog: a multi-franchise tenant's reps have non-overlapping setups.
            owner_id = self._rep_crm_user_id(params.get("provider_user_id") or "")
            if not owner_id:
                return []
            return await reads.detail_products(owner_id)
        if field == "special_activities":
            return await reads.special_activities(params.get("persona"))
        if field == "channel_options":
            return await reads.channel_options(params.get("persona"))
        if field == "customer_type_options":
            # One picklist for all five Customer Type slots (they're identical),
            # RecordType-scoped so ABS and OS/FRM/OCE get different lists.
            return await reads.customer_type_options(params.get("persona"))
        if field == "joint_interaction_search":
            # ABS-only: free-text Call2 name search (an MSL's own logged call).
            # Live CRM read, not identity-DB-backed like hcp_search/hco_search —
            # a Call2 record has no external_crm_mappings entry to search.
            # The too-short guard lives in the adapter, not here: the minimum
            # depends on the tenant's own Name format (ClientA anchors on a "C"
            # auto-number prefix), which this generic layer shouldn't know.
            q = params.get("q") or ""
            if not q.strip():
                return []
            limit = int(params.get("limit") or 25)
            return await reads.search_calls(q, limit, 0)
        if field == "key_messages":
            # {product_id: [{value, label}]} — active detailing KMs per product, live.
            # Scoped to the rep's own territory sharing group (see key_messages_soql)
            # so this matches exactly what that rep sees in iConnect, not every key
            # message ever associated with the product across every franchise.
            territory_groups = self._rep_territory_groups(
                params.get("provider_user_id") or ""
            )
            return await reads.key_messages(
                params.get("product_ids") or [], territory_groups
            )
        if field in ("discussion_topics", "resources", "indication"):
            # {product_id: [{value, label}]} — Product Discussion's per-product
            # Discussion Topics / Resources dependent picklists, live.
            # persona scopes the LOV to its own Call2_Discussion record type
            # (ABS -> MeetingBrief_vod) — Master over-offers on some products.
            return await reads.discussion_field_options(
                field, params.get("product_ids") or [], params.get("persona")
            )
        if field == "aligned_hcps":
            return await self._aligned_accounts(
                reads.hcps_in_territories, params.get("provider_user_id") or ""
            )
        if field == "aligned_hcos":
            return await self._aligned_accounts(
                reads.hcos_in_territories, params.get("provider_user_id") or ""
            )
        if field == "hco_hcps":
            # HCO-first flow: the selected HCO's child HCPs (account_id = the HCO).
            hco_id = params.get("account_id")
            hcps = await reads.hcps_for_hco(hco_id) if hco_id else []
            seen: dict[str, dict] = {}
            for hcp in hcps:
                account_id = hcp.get("account_id")
                if account_id and account_id not in seen:
                    seen[account_id] = {
                        "label": hcp.get("name") or account_id,
                        "value": account_id,
                    }
            return list(seen.values())
        if field == "parent_hcos":
            hcos = await reads.parent_hcos(
                params.get("hcp_ids") or [], params.get("persona")
            )
            seen: dict[str, dict] = {}
            for hco in hcos:
                hco_id = hco.get("hco_id")
                if hco_id and hco_id not in seen:
                    seen[hco_id] = {
                        "label": hco.get("hco_name") or hco_id,
                        "value": hco_id,
                    }
            return list(seen.values())
        if field == "product_strategies":
            # {product_id: [{value, label}]} — MSL Medical Discussion's Category,
            # a lookup (not a picklist) filtered by product (see reads.py).
            # discussion_type additionally scopes it to the Proactive/Reactive
            # Company-Initiative-vs-disease-state split.
            return await reads.product_strategies(
                params.get("product_ids") or [], params.get("discussion_type")
            )
        if field == "product_tactics":
            # {category_id: [{value, label}]} — MSL Medical Discussion's Topic,
            # cascades from Category.
            return await reads.product_tactics(params.get("category_ids") or [])
        if field == "materials":
            # MSL Medical Discussion's Materials — a dependent picklist controlled
            # by the product's own name (zvod_Product_Map_vod__c), not its Id.
            return await reads.materials(params.get("product_name") or "")
        if field == "hcp_addresses":
            # Union of every selected HCP's addresses AND the HCO's — a call can be
            # logged at any attendee's site or the org's. Each option carries a
            # `subtitle` naming its source (the HCP or the Organization) so the sets
            # stay distinguishable in the one dropdown. Deduped by address id (HCPs,
            # in `hcp_ids` order, first). `account_id` is also honored (singular,
            # legacy) so a frontend build that hasn't picked up `hcp_ids` yet still
            # works during a rolling deploy — the two repos ship independently.
            merged: dict[str, dict] = {}
            sources: list[tuple[str | None, str]] = [
                (hcp_id, "HCP") for hcp_id in (params.get("hcp_ids") or [])
            ]
            if params.get("account_id"):
                sources.append((params["account_id"], "HCP"))
            sources.append((params.get("hco"), "Organization"))
            attempted = False
            for acct, role in sources:
                if not acct:
                    continue
                attempted = True
                name = self._account_name(acct)
                subtitle = f"{role} · {name}" if name else role
                for a in await reads.addresses_for_account(acct):
                    if a.get("address_id") and a["address_id"] not in merged:
                        merged[a["address_id"]] = {
                            "label": _address_label(a),
                            "value": a["address_id"],
                            "subtitle": subtitle,
                        }
            if not merged and attempted:
                logger.debug(
                    "hcp_addresses resolved to zero Salesforce addresses "
                    "(hcp_ids=%s, account_id=%s, hco=%s)",
                    params.get("hcp_ids"),
                    params.get("account_id"),
                    params.get("hco"),
                )
            return list(merged.values())
        raise ValueError(f"Unknown CRM options field: {field!r}")

    def _account_name(self, account_id: str) -> str | None:
        """The account's display name from the DB CRM mapping (HCP or HCO), for the
        address subtitle. None if unresolvable — the role label alone is then shown."""
        if not (self._identity and account_id):
            return None
        try:
            mapping = self._identity.mapping_by_provider_id(account_id) or {}
        except Exception:
            return None
        return mapping.get("provider_name") or mapping.get("name")

    async def _aligned_accounts(self, reader, provider_user_id: str) -> list[dict]:
        """The rep's territory accounts (HCPs or HCOs, per ``reader``): rep → territory
        (identity resolver) → the CRM's accounts in that territory. Empty if unresolvable.
        Options are built by ``_directory_option`` — see its docstring for the
        ``subtitle`` format, shared with ``_directory_search`` (the full-directory,
        non-territory-scoped sibling of this method)."""
        territories = self._rep_territories(provider_user_id)
        if not territories:
            return []
        seen: dict[str, dict] = {}
        for acc in await reader(territories):
            account_id = acc.get("account_id")
            if account_id and account_id not in seen:
                seen[account_id] = _directory_option(account_id, acc)
        return list(seen.values())

    async def _directory_search(
        self,
        tenant: str,
        reads: CrmReadsPort,
        mapping_type: str,
        is_hcp: bool,
        query: str,
        limit: int,
    ) -> list[dict]:
        """Search the FULL HCP/HCO directory by name (not territory-scoped — "add
        an account outside my alignment") — the same DB-fuzzy-match
        (``search_accounts_by_type_fuzzy``) + live-address/specialty-enrichment
        pattern already proven by ``/v2/alignments/live``'s ``_live_db_accounts``,
        reused here so a rep sees the same identifying info searching as browsing
        the aligned default list (``_aligned_accounts``). Blank query -> ``[]``
        (unlike ``/v2/alignments/live``, which lists alphabetically on blank —
        this field's default/browse view is ``_aligned_accounts``, not this).

        ``value`` stays the raw Salesforce Account Id (``provider_id`` — what the
        form submits as ``Account_vod__c``), never the MDM/external id
        (``acme_id``), which is carried separately for the subtitle's
        "ID: ..." suffix only — same convention ``_aligned_accounts``/
        ``territory_hcps_soql``/``territory_hcos_soql`` already use via
        ``mdm_id``/``corp_id``."""
        if not query.strip():
            return []
        from control_plane.features.call_logging.services.stores import (
            external_crm_mappings as mappings_repo,
        )

        matches, _has_more = mappings_repo.search_accounts_by_type_fuzzy(
            mapping_type, query, tenant=tenant, page=1, page_size=limit
        )
        if not matches:
            return []
        id_key = "mdm_id" if is_hcp else "corp_id"
        seen: dict[str, dict] = {}
        for m in matches:
            account_id = m.get("provider_id")
            if account_id and account_id not in seen:
                seen[account_id] = {
                    "name": m.get("provider_name") or account_id,
                    id_key: m.get("acme_id"),
                }
        account_ids = list(seen)
        try:
            addresses = await reads.addresses_for_accounts(account_ids)
        except Exception:
            logger.warning(
                "[crm] Directory-search address enrichment failed (tenant=%s, "
                "%d accounts)",
                tenant,
                len(account_ids),
                exc_info=True,
            )
            addresses = {}
        specialties: dict[str, str] = {}
        if is_hcp:
            try:
                specialties = await reads.specialties_for_accounts(account_ids)
            except Exception:
                logger.warning(
                    "[crm] Directory-search specialty enrichment failed "
                    "(tenant=%s, %d accounts)",
                    tenant,
                    len(account_ids),
                    exc_info=True,
                )
        levels = {}
        if not is_hcp:
            try:
                levels = await reads.account_levels_for_accounts(account_ids)
            except Exception:
                logger.warning(
                    "[crm] Directory-search account-level enrichment failed (tenant=%s)",
                    tenant,
                    exc_info=True,
                )
        options = []
        for account_id, acc in seen.items():
            acc.update(levels.get(account_id, {}))
            acc.update(addresses.get(account_id, {}))
            specialty = specialties.get(account_id)
            if specialty:
                acc["specialty"] = specialty
            options.append(_directory_option(account_id, acc))
        return options

    def _rep_crm_user_id(self, provider_user_id: str) -> str:
        """Rep email -> their Crm User Id (REP mapping's provider_id) — needed to
        scope My_Setup_Products_vod__c by OwnerId. Empty if unresolvable."""
        if not (self._identity and provider_user_id):
            return ""
        mapping = self._identity.mapping_by_acme_id("REP", provider_user_id)
        return (mapping or {}).get("provider_id") or ""

    def _rep_territories(self, provider_user_id: str) -> list[str]:
        if not (self._identity and provider_user_id):
            return []
        rows = self._identity.tam_territories(provider_user_id) or []
        return [t.get("provider_name") for t in rows if t.get("provider_name")]

    def rep_territories(self, provider_user_id: str) -> list[str]:
        """Public wrapper for ``_rep_territories`` — exposed so callers outside
        this class (e.g. the live-CRM alignments route, which needs the raw
        territory-scoped reads rather than the ``{label, value}``-shaped
        aligned_hcps/aligned_hcos options) can resolve a rep's territories
        without duplicating the identity-resolver wiring."""
        return self._rep_territories(provider_user_id)

    def _rep_territory_groups(self, provider_user_id: str) -> list[str]:
        """Franchise/territory sharing-group codes for a rep, e.g. territory
        ``250-OL-2330004`` -> group ``250-OL`` (Key_Message_vod__c's
        ``Groups_to_Share__c`` is keyed by this two-segment prefix, not the full
        territory id). Deduped; empty if the rep/territory can't be resolved."""
        groups = {
            "-".join(t.split("-")[:2])
            for t in self._rep_territories(provider_user_id)
            if t
        }
        return sorted(g for g in groups if g)


def _directory_subtitle(acc: dict) -> str | None:
    """ "<specialty> · <street>, <city>, <state> <zip> · ID: <mdm/corp id>" —
    disambiguates same-named accounts in a dropdown, e.g. two Salesforce accounts
    both named "21st Century Oncology" are distinct physical clinics, or three
    "SOUTHERN CANCER CENTER" accounts that share the exact same city/state/zip
    (street is what tells those apart; the id is the last-resort fallback when
    even that collides). Deliberately the SAME format the pre-call "Log a Note"
    HCP/HCO search already shows (``toDirectoryOption`` in the frontend's
    TASelectionModal.tsx, backed by ``/v2/alignments/live``) — a rep shouldn't
    see different identifying info for the same account depending on which
    screen/field they're on. Specialty is HCP-only; HCOs have none. ``None`` when
    the account carries none of these fields."""
    location = ", ".join(
        p for p in (acc.get("street"), acc.get("city"), acc.get("state")) if p
    )
    zip_code = acc.get("zip")
    if zip_code:
        location = f"{location} {zip_code}" if location else zip_code
    external_id = acc.get("mdm_id") or acc.get("corp_id")
    parts = [
        p
        for p in (
            acc.get("specialty"),
            acc.get("account_level"),
            location,
            f"ID: {external_id}" if external_id else None,
        )
        if p
    ]
    return " · ".join(parts) if parts else None


def _directory_option(account_id: str, acc: dict) -> dict:
    """{label, value, subtitle?} from an account dict shaped like
    ``parse_territory_hcps``/``parse_territory_hcos`` (or ``_directory_search``'s
    own matches) — the one place both build a dropdown option, so the aligned
    default list and the full-directory search can never drift apart again."""
    option = {"label": acc.get("name") or account_id, "value": account_id}
    for key in ("account_level", "account_level_code"):
        if acc.get(key):
            option[key] = acc[key]
    subtitle = _directory_subtitle(acc)
    if subtitle:
        option["subtitle"] = subtitle
    return option


def _address_label(addr: dict) -> str:
    # "<line1>, <line2>, <city>, <state> <zip>" — zip joins the state without a comma
    # (US convention), e.g. "209 W Spring St, Ste 304, Sylacauga, AL 35150".
    state_zip = " ".join(p for p in (addr.get("state"), addr.get("zip_code")) if p)
    parts = [
        addr.get("line_1"),
        addr.get("line_2"),
        addr.get("city"),
        state_zip,
    ]
    return ", ".join(p for p in parts if p) or addr.get("address_id", "")


class GetEntityValue(_ReadUseCase):
    async def execute(self, tenant: str, entity_type: str, target: str) -> dict:
        # target is the resolved CRM account id (HCP or HCO). Return its primary
        # address (site) + enrichment (credentials/salutation) so the form can
        # refresh those when the selected HCP changes.
        reads = self._reads(tenant)
        site = await reads.site_for_account(target)
        enrichment = await reads.account_enrichment(target)
        return {
            "provider_id": target,
            "entity_type": entity_type,
            "site_info": site,
            "credentials": enrichment.get("credentials"),
            "salutation": enrichment.get("salutation"),
        }
