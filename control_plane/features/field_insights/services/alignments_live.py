"""Live-CRM alignment directory service.

The data logic behind ``GET /api/v2/alignments/live`` — kept out of the route
module so that layer stays HTTP-only (params, auth, response envelope, status
codes), per this repo's per-feature ``routes/`` + ``services/`` split.

WHAT THIS PRODUCES
------------------
One ranked page of HCP/HCO directory rows, concatenating two sources in order:

1. **The rep's own CRM territory**, read live from Salesforce
   (``ObjectTerritory2Association``) in one shot, then ranked in memory by the
   persona's OPAL account levels and name. These rows carry
   ``is_aligned: True``.
2. **Everything else** — the tenant-wide DB-backed listing over
   ``external_crm_mappings``, minus anything already emitted by (1). These
   rows carry ``is_aligned: False`` (but only when alignment is actually
   knowable — see ``_live_db_accounts``).

WHY THE TAIL IS NOT ALSO LEVEL-RANKED
-------------------------------------
``JJ_Account_Level__c`` is not indexed in Salesforce, so it can only refine an
already-selective predicate, never be the selective one. Measured against prod
(21M accounts, ~3M of them business):

    territory + level ....................  0.4s
    prefix 'onc%' + level ................  0.8s
    contains '%onc%' + level .............. 50.5s
    level with NO name filter ............. QUERY_TIMEOUT (>123s)
    plain org-wide browse, no level ....... 10.2s HCO / 19.7s HCP
    org-wide browse + territory exclusion . 46.8s

So ordering the org-wide tail by level is unreachable from SOQL at any usable
latency; it would need the level persisted to Postgres. The territory tier —
the part a rep actually works from — is fully ranked.

Copied from ``hcp_directory/services/alignments_live_service.py``. Changes: the
CRM mapping reads and ``resolve_crm`` go through call_logging's public package
(``CallLogging`` keeps the old ``mappings_repo.*`` method names);
``AlignmentEntityType`` comes from this feature's copy of the shared helper.
The account-level rules come from the deployment's client pack
(``CrmV2Pack.account_levels``; every client reads the same levels, as before;
client packs step 2).
"""

import asyncio

from libs.logging.logging import get_logger

from control_plane.features.call_logging import CallLogging, resolve_crm
from control_plane.features.call_logging.extension_points import CrmV2Pack
from control_plane.features.field_insights.services.provider_user import (
    AlignmentEntityType,
)
from control_plane.tenancy import get_extensions

logger = get_logger(__name__)


def _account_levels():
    """The account levels, from the deployment's client pack."""
    return get_extensions().get(CrmV2Pack).account_levels()


# Live-CRM provider name resolve_crm expects (see integrations/v2/composition/
# factory.py's _SUPPORTED_PROVIDERS) — distinct from the crm_call_records
# "crm-salesforce" provider string, which is a different vocabulary.
_LIVE_CRM_PROVIDER = "crm"

# Over-fetch bounds for the unaligned tail when a persona level restriction is
# active. Postgres carries no level column, so that page is paginated BEFORE
# the Salesforce enrichment the filter needs; the restricted tail therefore
# pages over RAW WINDOWS instead of over result rows. Page N reads raw rows
# [(N-1) * FACTOR * limit, N * FACTOR * limit) and serves every keeper in that
# window. Consecutive windows tile the raw list exactly — no overlap (which
# would repeat accounts in the dropdown) and no gaps (which would hide
# accounts) — at the cost of a VARIABLE page size: 0 up to FACTOR * limit rows,
# bounded by the cap. 3x is sized off prod: L2+L3 are ~1.01M of the ~3M
# business accounts (~34%), so ~3 raw rows yield ~1 keeper and a window usually
# lands near a full page. The cap is what keeps this bounded — one page must
# never turn into an org-wide scan.
_RESTRICTED_OVERFETCH_FACTOR = 3
_RESTRICTED_OVERFETCH_CAP = 300


def _level_allowed(level: str | None, restricted: tuple[str, ...]) -> bool:
    """Whether one row survives the acting persona's level restriction.

    An empty ``restricted`` means "no restriction" — every persona but OCE, and
    every HCP listing — so this is a no-op unless a restriction is in force.

    Untagged accounts are DROPPED: an account with no level is not L2 or L3,
    which is the literal requirement. That is the single ``if not level`` line
    below — flip it to ``return True`` if the client ever reverses it.
    """
    if not restricted:
        return True
    if not level:
        return False
    return level in restricted


def _persona_code(tenant: str, provider_user_id: str) -> str:
    """The acting rep's persona code, from the tenant's user-seeder cache.

    Resolved server-side rather than taken from the client: the frontend only
    has the DISPLAY label (``ClientAUserSeederProvider._display_persona`` renders
    ``"PMAM - Bladder"`` — code plus sub-TA, and "CAR-T OS" for CARVYKTI-only
    OS reps), which matches no key in ``account_levels.PERSONA_LEVELS``. The
    seeder returns the raw ``persona_code`` the map is actually keyed on, and
    it is keyed by the same ``provider_user_id`` the territory lookup uses, so
    persona and territory can't disagree about which rep they describe.

    Returns "" when unresolvable — the caller then applies no level preference,
    which is a safe degradation (territory-then-alphabetical), not an error.
    """
    if not (tenant and provider_user_id):
        return ""
    try:
        from control_plane.tenancy import client_user_directory

        data = (
            client_user_directory(tenant).get_user_data(tenant, provider_user_id) or {}
        )
        return (data.get("persona_code") or "").strip()
    except Exception as e:
        logger.warning(f"[v2] Persona lookup failed for {provider_user_id}: {e}")
        return ""


async def _rep_territories(provider_user_id: str, reads) -> list[str]:
    """The rep's territory names — seeded mapping first, live SOQL as fallback.

    Mapping-first because it is an indexed local read versus ~610ms for the
    ``UserTerritory2Association`` query (measured against prod), and the same
    mapping-first + self-heal shape ``enrich._resolve_cached_record_type_id``
    already uses. The live fallback covers a rep the TAM_TERRITORY seeder
    hasn't run over yet, so a new joiner gets territory-first ordering on their
    first day instead of silently falling through to the untiered list.
    """
    if not provider_user_id:
        return []
    try:
        mappings_repo = CallLogging()

        # Keyed by the rep's EMAIL, not their Crm User Id — despite
        # get_tam_territories' docstring saying "acme_id: TAM's Crm User
        # ID". The seeder is authoritative and writes the email
        # (clienta_crm_bulk_sync's _map_tam_territory -> (email, terr, terr,
        # terr)), the live rows agree ('aabdela3@its.clienta.com'), and
        # read_ops._rep_territories — the existing working caller — passes
        # provider_user_id straight through. Resolving REP -> Crm User Id
        # first and querying on that matches zero rows, silently.
        rows = mappings_repo.get_tam_territories(provider_user_id, None) or []
        names = [t.get("provider_name") for t in rows if t.get("provider_name")]
        if names:
            return names
    except Exception as e:
        logger.warning(f"[v2] Territory mapping lookup failed: {e}")
    try:
        return await reads.territories_for_user(provider_user_id)
    except Exception as e:
        logger.warning(f"[v2] Live territory lookup failed: {e}")
        return []


def _territory_rows(
    raw: list[dict],
    is_hcp: bool,
    query: str,
    levels: tuple,
    restricted: tuple[str, ...] = (),
) -> list[dict]:
    """Shape the rep's territory accounts into directory rows and rank them.

    Ordering is (persona-level rank, name) — the persona's own OPAL levels
    first in their declared order, everything else (including the ~46% of
    business accounts with no level at all) after, alphabetical within each
    band. ``levels`` is empty for HCP listings and for an unknown persona, and
    the sort then degrades cleanly to plain alphabetical.

    Name matching is done here in memory rather than in the SOQL: the territory
    set is already in hand, so a substring match costs nothing and preserves
    the CONTAINS semantics the DB-backed tail uses. Pushing it into SOQL would
    have forced a prefix anchor (a leading wildcard org-wide measured 44s, and
    the two halves of one list must not disagree about what "matches").

    ``restricted`` (non-empty only for a level-restricted persona, and only on
    HCO listings) DROPS every row outside those levels before the sort — a
    filter, not a re-rank.
    """
    needle = (query or "").strip().lower()
    rows = []
    for acc in raw:
        account_id = acc.get("account_id")
        acme_id = acc.get("mdm_id") if is_hcp else acc.get("corp_id")
        name = acc.get("name") or ""
        if not account_id or not acme_id:
            continue
        if needle and needle not in name.lower():
            continue
        if not _level_allowed(acc.get("account_level"), restricted):
            continue
        # True by construction: every row here came from the rep's own
        # ObjectTerritory2Association read.
        row = {"label": name or acme_id, "value": acme_id, "is_aligned": True}
        for key in (
            "street",
            "city",
            "state",
            "zip",
            "specialty",
            "account_level",
            "account_level_code",
        ):
            if acc.get(key):
                row[key] = acc[key]
        rows.append(row)
    if rows:
        # Resolved once per call (not per row); only when there is a row to
        # rank, as before.
        account_levels = _account_levels()
        rows.sort(
            key=lambda r: (
                account_levels.level_rank(r.get("account_level"), levels),
                (r.get("label") or "").lower(),
            )
        )
    return rows


async def _live_db_accounts(
    tenant: str,
    entity_type: AlignmentEntityType,
    query: str,
    page: int,
    limit: int,
    offset: int | None = None,
    exclude_acme_ids: list[str] | None = None,
    alignment_known: bool = False,
    restricted_levels: tuple[str, ...] = (),
) -> tuple[list[dict], bool]:
    """DB-backed HCP/HCO account listing, live-metadata-enriched — the sole
    data source for ``/live`` now (no more rep-territory scoping via live
    SOQL). The base match comes from ``external_crm_mappings``
    (``search_accounts_by_type_fuzzy`` — pg_trgm similarity + substring on
    ``provider_name`` when ``query`` is non-blank, plain alphabetical when
    blank — GIN-indexed either way, paginated), which is NOT territory-scoped:
    a rep can browse or search the whole tenant-wide directory, not just
    their own alignment.

    Only the matched PAGE (<= ``limit`` rows) is enriched from Crm —
    city/state via a batched ``Address_vod__c`` lookup, plus (HCP only)
    ``Specialty_1_vod__c`` via a small batched Account query (the DB row has
    no specialty column). ``value`` is the MDM/external id (``acme_id`` —
    never the raw Salesforce Account Id), the same id vocabulary
    ``pre_selected_context``'s downstream consumer
    (``resolve_pre_selected_context`` in
    the client's ``vapi/tools.py``) matches against — a raw
    Salesforce Id here would silently fail that match.

    Returns ``(rows, has_more)`` — ``has_more`` is True when a full page came
    back (there may be another page), used by the route to report pagination
    without a separate ``COUNT()`` query."""
    is_hcp = entity_type == AlignmentEntityType.HCP
    mapping_type = "HCP" if is_hcp else "HCO"

    mappings_repo = CallLogging()

    # HCO only: no person account carries a level, so restricting an HCP
    # listing would filter every row away.
    restricted = () if is_hcp else restricted_levels
    # The level lives in Salesforce, not Postgres, so this page is paginated
    # BEFORE the enrichment the restriction needs. Read a bounded raw WINDOW
    # instead of a page and serve whatever survives the filter (see
    # _RESTRICTED_OVERFETCH_FACTOR): the offset advances by a whole window per
    # page, so consecutive pages neither repeat nor skip raw rows, and the
    # served page size varies rather than being trimmed to ``limit``.
    fetch_limit = limit
    if restricted:
        fetch_limit = min(
            limit * _RESTRICTED_OVERFETCH_FACTOR, _RESTRICTED_OVERFETCH_CAP
        )
        if offset is not None:
            offset = offset * max(1, fetch_limit // limit)

    matches, has_more = mappings_repo.search_accounts_by_type_fuzzy(
        mapping_type,
        query,
        tenant=tenant,
        page=page,
        page_size=fetch_limit,
        offset=offset,
        exclude_acme_ids=exclude_acme_ids,
    )
    if not matches:
        return [], has_more

    seen: dict[str, dict] = {}
    account_id_by_acme_id: dict[str, str] = {}
    for m in matches:
        acme_id = m["acme_id"]
        if acme_id in seen:
            continue
        seen[acme_id] = {
            "label": m["provider_name"] or acme_id,
            "value": acme_id,
        }
        # Rows here are the tenant-wide tail, with the rep's territory already
        # excluded — so they ARE unaligned, but only say so when the territory
        # read actually succeeded. If it failed or the rep has no territory we
        # genuinely don't know, and the key is omitted rather than asserting a
        # false negative on every row (same "absent when unknown" convention as
        # city/specialty/account_level).
        if alignment_known:
            seen[acme_id]["is_aligned"] = False
        account_id_by_acme_id[acme_id] = m["provider_id"]

    accounts = list(seen.values())
    await _enrich_accounts(tenant, is_hcp, accounts, account_id_by_acme_id)

    if restricted:
        # Filter only now that the levels are known, and serve EVERY keeper in
        # the window — trimming to ``limit`` here would silently drop accounts
        # the next window can no longer reach. ``has_more`` is already "the raw
        # window came back full", i.e. there are more raw rows behind it.
        accounts = [
            a for a in accounts if _level_allowed(a.get("account_level"), restricted)
        ]
    return accounts, has_more


async def _enrich_accounts(
    tenant: str,
    is_hcp: bool,
    accounts: list[dict],
    account_id_by_acme_id: dict[str, str],
) -> None:
    """Add live city/state/zip, plus specialty (HCP) or account level (HCO), to
    ``accounts`` in place, keyed by each row's Salesforce Account Id. Each lookup
    that fails just leaves its keys off."""
    account_ids = list(account_id_by_acme_id.values())

    services = resolve_crm(_LIVE_CRM_PROVIDER, tenant)
    reads = services.get_crm_options.reads_port(tenant)
    try:
        addresses = await reads.addresses_for_accounts(account_ids)
    except Exception as e:
        logger.warning(f"[v2] Search-result address enrichment failed: {e}")
        addresses = {}
    specialties: dict[str, str] = {}
    levels: dict[str, dict[str, str]] = {}
    if is_hcp:
        try:
            specialties = await reads.specialties_for_accounts(account_ids)
        except Exception as e:
            logger.warning(f"[v2] Search-result specialty enrichment failed: {e}")
    else:
        # HCO-only, mirroring specialty being HCP-only — and for the same
        # reason, not just symmetry: JJ_Account_Level__c is populated on zero
        # Person Accounts in prod (verified across all 21,024,909 accounts), so
        # querying it for HCP would buy a guaranteed-empty result at the cost of
        # an extra SOQL round-trip on every typeahead page.
        try:
            levels = await reads.account_levels_for_accounts(account_ids)
        except Exception as e:
            logger.warning(f"[v2] Search-result account-level enrichment failed: {e}")

    for acc in accounts:
        account_id = account_id_by_acme_id.get(acc["value"])
        if not account_id:
            continue
        address = addresses.get(account_id)
        if address:
            acc.update(address)
        specialty = specialties.get(account_id)
        if specialty:
            acc["specialty"] = specialty
        level = levels.get(account_id)
        if level:
            acc.update(level)


async def _affiliated_hcps(reads, hco_id: str) -> list[dict]:
    """The HCO's affiliated HCPs from iConnect; empty if the read fails, so the
    list falls back to plain territory order."""
    try:
        return await reads.affiliated_hcps_for_hco(hco_id)
    except Exception as e:
        logger.warning(f"[v2] Affiliation lookup for HCO {hco_id} failed: {e}")
        return []


def _affiliated_first(
    affiliated_hcps: list[dict],
    query: str,
    territory_rows: list[dict],
    alignment_known: bool,
) -> tuple[list[dict], dict[str, str]]:
    """Reorder the HCP head of the list around a selected HCO: HCPs affiliated
    with it that are in the rep's territory, then the rest of the territory, then
    affiliated HCPs outside it. Affiliated rows carry ``is_affiliated: True``; the
    key is absent on every other row.

    ``affiliated_hcps`` are iConnect accounts (``{account_id, name, mdm_id}``, see
    ``affiliated_hcps_for_hco``). Returns ``(head, pending)``. ``pending`` maps
    each out-of-territory affiliated row's ``value`` to its Salesforce Account Id;
    those rows are not enriched yet, so the caller enriches only the ones that land
    on the served page.
    """
    affiliated = {h["mdm_id"] for h in affiliated_hcps if h.get("mdm_id")}
    aligned_ids = {r["value"] for r in territory_rows}

    needle = (query or "").strip().lower()
    unaligned: list[dict] = []
    pending: dict[str, str] = {}
    for h in sorted(affiliated_hcps, key=lambda h: (h.get("name") or "").lower()):
        mdm_id = h.get("mdm_id")
        name = h.get("name") or mdm_id
        if not mdm_id or mdm_id in aligned_ids or mdm_id in pending:
            continue
        if needle and needle not in (name or "").lower():
            continue
        row = {"label": name, "value": mdm_id, "is_affiliated": True}
        if alignment_known:
            row["is_aligned"] = False
        unaligned.append(row)
        pending[mdm_id] = h["account_id"]

    head = (
        [
            {**r, "is_affiliated": True}
            for r in territory_rows
            if r["value"] in affiliated
        ]
        + [r for r in territory_rows if r["value"] not in affiliated]
        + unaligned
    )
    return head, pending


async def ranked_accounts(
    tenant: str,
    entity_type: AlignmentEntityType,
    query: str,
    page: int,
    limit: int,
    provider_user_id: str,
    hco_id: str = "",
) -> tuple[list[dict], bool]:
    """The ranked directory page: the rep's territory first, then the rest.

    Two sources, concatenated in that order:

    1. **The rep's own territory**, read live from Salesforce
       (``ObjectTerritory2Association``) in one shot and ranked in memory by
       the persona's OPAL levels, then name.
    2. **Everything else** — the existing DB-backed tenant-wide listing,
       unchanged, minus anything already emitted in (1).

    A level-RESTRICTED persona (OCE — see
    ``account_levels.PERSONA_RESTRICTED_LEVELS``) additionally has both
    sources filtered down to its levels, untagged accounts included in what is
    dropped. That applies to HCO listings only. Its tail then pages over raw
    windows rather than result rows, so a restricted page can come back with
    fewer or more than ``limit`` rows — see ``_RESTRICTED_OVERFETCH_FACTOR``.

    Why the tail is not also level-tiered: ``JJ_Account_Level__c`` is not
    indexed in Salesforce, so it can only refine an already-selective
    predicate. Measured against prod — territory + level 0.4s, prefix + level
    0.8s, but level with no name filter TIMES OUT (>123s), contains + level
    50.5s, and even a plain unfiltered org-wide browse is 10.2s (HCO) / 19.7s
    (HCP), rising to 46.8s once the territory exclusion needed for dedup is
    added. Level-ordering the org-wide tail is therefore not reachable from
    SOQL at any acceptable latency; it needs the level persisted to Postgres.
    The territory tier — the part a rep actually works from — is fully ranked.

    ``hco_id`` (HCP listings only) is the MDM id of an HCO the rep has already
    picked. HCPs affiliated with it move to the front — see
    ``_affiliated_first``.
    """
    is_hcp = entity_type == AlignmentEntityType.HCP
    # No person account carries JJ_Account_Level__c (0 of 17.9M in prod), so an
    # HCP listing has no level axis to rank on and stays territory-then-name —
    # skip the persona lookup entirely rather than resolve it unused.
    levels: tuple[str, ...] = ()
    # Levels a restricted persona (OCE) may see AT ALL — a filter, not a
    # re-rank. Empty for every other persona and for HCP listings.
    restricted: tuple[str, ...] = ()
    if not is_hcp:
        # to_thread: _persona_code is a synchronous DB read (SyncSessionLocal),
        # and blocking the event loop here would stall every other request on
        # this worker.
        persona = await asyncio.to_thread(_persona_code, tenant, provider_user_id)
        account_levels = _account_levels()
        levels = account_levels.levels_for_persona(persona)
        restricted = account_levels.restricted_levels_for_persona(persona)

    services = resolve_crm(_LIVE_CRM_PROVIDER, tenant)
    reads = services.get_crm_options.reads_port(tenant)

    # Started before the territory read so the two Salesforce round-trips overlap.
    hco_id = (hco_id or "").strip()
    affiliated_task = (
        asyncio.create_task(_affiliated_hcps(reads, hco_id))
        if is_hcp and hco_id
        else None
    )

    territory_rows: list[dict] = []
    # Whether we can speak to alignment at all. False when the rep has no
    # territory or the CRM read failed — see _live_db_accounts.
    alignment_known = False
    territories = await _rep_territories(provider_user_id, reads)
    if territories:
        try:
            fetch = reads.hcps_in_territories if is_hcp else reads.hcos_in_territories
            territory_rows = _territory_rows(
                await fetch(territories), is_hcp, query, levels, restricted
            )
            alignment_known = True
        except Exception as e:
            # A territory read failing degrades to the untiered tenant-wide
            # list rather than 500-ing — the rep still gets a usable directory.
            logger.warning(f"[v2] Territory tier failed, serving untiered: {e}")

    head, pending = territory_rows, {}
    if affiliated_task:
        affiliated_hcps = await affiliated_task
        if affiliated_hcps:
            head, pending = _affiliated_first(
                affiliated_hcps, query, territory_rows, alignment_known
            )

    offset = (page - 1) * limit
    page_rows = head[offset : offset + limit]
    to_enrich = {
        r["value"]: pending[r["value"]] for r in page_rows if r["value"] in pending
    }
    if to_enrich:
        await _enrich_accounts(
            tenant,
            is_hcp,
            [r for r in page_rows if r["value"] in to_enrich],
            to_enrich,
        )
    if len(page_rows) == limit:
        # Page sits entirely inside the territory tier; there is always more
        # behind it (the tenant-wide tail), so has_more is unconditionally True.
        return page_rows, True

    # Page is past the territory tier, or straddles its end — top up from the
    # DB tail, offsetting by however much of the tier we've already consumed.
    tail_offset = max(0, offset - len(head))
    tail_limit = limit - len(page_rows)
    tail, tail_has_more = await _live_db_accounts(
        tenant,
        entity_type,
        query,
        page,
        tail_limit,
        offset=tail_offset,
        exclude_acme_ids=[r["value"] for r in head],
        alignment_known=alignment_known,
        restricted_levels=restricted,
    )
    return page_rows + tail, tail_has_more
