"""BuildPrefill use-case — session draft facts → the form's prefilled values.

Orchestration: enrich the account via CRM reads (credentials + primary address),
then hand facts + enrichment to the tenant's pure prefill mapper (which knows the
form field ids). Returns a values dict keyed by form field id.

Copied from ``integrations/v2/application/build_prefill.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

import difflib
from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.services.read_ops import _ReadUseCase

logger = get_logger(__name__)

# tenant mapper factory: (tenant, persona) -> the (facts, enrichment, site) -> values
# mapper. persona picks the field-id shape (e.g. MSL vs OS/FRM) — see
# clienta/crm_v2/prefill.py::resolve_mapper.
MapperFactory = Callable[[str, str], Callable[[dict, dict, dict | None], dict]]


def _best_match(label: str | None, options: list[dict]) -> dict | None:
    """The option whose label is the closest (stdlib difflib ratio) match to
    ``label`` — always the single best of whatever options exist, regardless
    of how weak the match is (an explicit product decision: never leave a
    medical_discussions entry's category/topic blank as long as the live
    picklist returned at least one option). None only when there's no label
    to match or no options to match against."""
    if not label or not options:
        return None
    norm = label.strip().lower()
    return max(
        options,
        key=lambda o: difflib.SequenceMatcher(
            None, norm, (o.get("label") or "").strip().lower()
        ).ratio(),
    )


def _address_by_name(addresses: list[dict], site_name: str | None) -> dict | None:
    """Best address whose street/city text appears in the extract's site name (e.g.
    address "18 W Main St" / city "Mount Jewett" ⊂ "Mount Jewett Oncology - 18 W Main
    St"). Returns None if nothing matches."""
    if not site_name:
        return None
    s = site_name.lower()
    best, best_score = None, 0
    for a in addresses:
        name = (a.get("name") or "").strip().lower()
        city = (a.get("city") or "").strip().lower()
        score = (2 if name and name in s else 0) + (1 if city and city in s else 0)
        if score > best_score:
            best, best_score = a, score
    return best


class BuildPrefill(_ReadUseCase):
    def __init__(
        self,
        config,
        client_factory,
        reads_factory,
        mapper_factory: MapperFactory,
        identity_resolver=None,
        brand_alias_resolver: Callable[[str], list[str]] | None = None,
    ):
        super().__init__(config, client_factory, reads_factory)
        self._mapper_factory = mapper_factory
        self._identity = identity_resolver
        # Optional, tenant-supplied: a spoken combo/acronym brand mention (e.g.
        # "Tec-Dara", "TAL") -> the real marketed brand name(s) it represents, for
        # names that don't already exact-match the rep's product list. Data-driven
        # (a lookup table, not prompt text) so new aliases/franchises are a table
        # edit, not a prompt edit. None for tenants without one (no-op).
        self._brand_alias_resolver = brand_alias_resolver

    async def execute(
        self,
        tenant: str,
        facts: dict,
        provider_user_id: str = "",
        persona: str = "os",
    ) -> dict:
        facts = facts or {}
        # Session HCPs carry MDM ids — resolve each to its CRM account id via the
        # identity mapping (external_crm_mappings). Ids with no mapping (or already
        # CRM account ids) pass through unchanged, so this is safe either way.
        facts = await self._resolve_accounts(tenant, facts)
        # Discussed brand names → product ids via the live product mapping (DB, seeded
        # from Crm My_Setup) — no hardcoded catalog. Also re-key per-brand notes to
        # product ids so the pure mapper stays id-only. Also resolves each
        # medical_discussions[] entry's product_name the same way (MSL-only; a
        # no-op when facts carries no medical_discussions).
        facts = await self._resolve_products(tenant, facts, provider_user_id)
        # MSL-only, data-gated (not persona-gated — matches this file's existing
        # convention elsewhere): resolve each medical_discussions[] entry's free-text
        # category_label/topic_label to real, live Salesforce Category/Topic ids.
        if facts.get("medical_discussions"):
            facts = await self._resolve_medical_discussion_categories(tenant, facts)
        # An account-level call states its HCO explicitly (extract account.hco_id) —
        # resolve it to the CRM account so the HCO field prefills and the Call Type
        # is Group Detail, even for a single attendee. Set before _with_group_hco so
        # an explicit account wins over the derive-from-attendees rule.
        facts = await self._resolve_hco(tenant, facts)
        # The rep's territory isn't in the session — resolve it from the identity
        # mapping (best-effort) so the territory field prefills.
        if self._identity and provider_user_id and not facts.get("territory"):
            try:
                rows = self._identity.tam_territories(provider_user_id) or []
                territory = next(
                    (t.get("provider_name") for t in rows if t.get("provider_name")),
                    None,
                )
                if territory:
                    facts = {**facts, "territory": territory}
            except Exception as exc:
                logger.warning(
                    f"prefill: territory resolve failed for {provider_user_id}: {exc}"
                )
        account_id = facts.get("account_id")
        # Crm enrichment is best-effort: the OS form must always render its full
        # field set, so a CRM read failure (bad creds, timeout, missing field)
        # degrades to empty enrichment/site — that field just prefills empty for
        # the rep to fill — rather than 500ing the whole form.
        enrichment: dict = {}
        site: dict | None = None
        if account_id:
            reads = self._reads(tenant)
            facts = await self._with_group_hco(reads, facts)
            try:
                enrichment = await reads.account_enrichment(account_id)
            except Exception as exc:
                logger.warning(
                    f"prefill: account_enrichment failed for {account_id}: {exc}"
                )
            site = await self._resolve_site(reads, account_id, facts)
        return self._mapper_factory(tenant, persona)(facts, enrichment, site)

    async def _resolve_site(self, reads, account_id: str, facts: dict) -> dict | None:
        """The call's address = the session's actual site of care, matched against the
        account's addresses by external id, then by site name (the extract's site id
        is a client id that rarely equals the Crm address External_ID, but the name
        does match one of the account's addresses). Falls back to the primary address.
        """
        try:
            addresses = await reads.addresses_for_account(account_id)
        except Exception as exc:
            logger.warning(
                f"prefill: addresses_for_account failed for {account_id}: {exc}"
            )
            addresses = []
        if not addresses:
            try:
                return await reads.site_for_account(account_id)
            except Exception as exc:
                logger.warning(
                    f"prefill: site_for_account failed for {account_id}: {exc}"
                )
                return None
        site_id, site_name = facts.get("site_id"), facts.get("site_name")
        # 1) exact external-id match (orgs where the site id IS the address External_ID)
        if site_id:
            match = next(
                (a for a in addresses if str(a.get("external_id")) == str(site_id)),
                None,
            )
            if match:
                return match
        # 2) name/city match against the extract's site name
        match = _address_by_name(addresses, site_name)
        if match:
            return match
        # 3) primary (addresses are ordered Primary first)
        return addresses[0]

    async def _with_group_hco(self, reads, facts: dict) -> dict:
        """Group Detail: the HCO derives from the selected HCP(s). If 2+ attendees
        share a common parent HCO (their organization), prefill it (→ Call Type =
        Group Detail). A single HCP defaults to Detail Only — the rep adds an HCO to
        escalate. (The primary HCP's site → account is checked at validation time.)"""
        if facts.get("hco_account_id"):
            return facts
        attendees = list(facts.get("attendee_account_ids") or [])
        if len(attendees) < 2:
            return facts
        try:
            parents = await reads.parent_hcos(attendees)
        except Exception as exc:
            logger.warning(f"prefill: parent_hcos failed for {attendees}: {exc}")
            return facts
        by_hcp: dict[str, set] = {a: set() for a in attendees}
        for parent in parents:
            hcp, hco = parent.get("hcp_id"), parent.get("hco_id")
            if hcp in by_hcp and hco:
                by_hcp[hcp].add(hco)
        common = set.intersection(*by_hcp.values()) if by_hcp else set()
        return {**facts, "hco_account_id": sorted(common)[0]} if common else facts

    async def _resolve_products(
        self, tenant: str, facts: dict, provider_user_id: str = ""
    ) -> dict:
        """Resolve discussed brands → product ids from the rep's own Detailing
        Priority (live, per-rep — not a shared catalog) and re-key per-brand notes
        to product ids. No-op without an identity resolver/rep, or when explicit
        product_ids are already present."""
        if not self._identity:
            return facts
        try:
            owner_id = ""
            mapping = self._identity.mapping_by_acme_id("REP", provider_user_id)
            if mapping:
                owner_id = mapping.get("provider_id") or ""
            products = (
                await self._reads(tenant).detail_products(owner_id) if owner_id else []
            )
        except Exception as exc:
            logger.warning(f"prefill: product lookup failed: {exc}")
            return facts
        name_to_id = {
            (p.get("label") or "").strip().lower(): p.get("value")
            for p in products
            if p.get("value")
        }

        def _ids_for(name: str) -> list[str]:
            """A brand name's product id(s) — the direct exact match, or (when that
            misses) the ids of the real brand(s) a combo/acronym mention expands to
            (e.g. "Tec-Dara" -> TECVAYLI + DARZALEX FASPRO). A brand the rep doesn't
            carry (or a non-client drug named in a combo) simply yields no id — the
            resolver only ever returns brand NAMES, never invents an id."""
            key = (name or "").strip().lower()
            direct = name_to_id.get(key)
            if direct:
                return [direct]
            if not self._brand_alias_resolver:
                return []
            expanded = self._brand_alias_resolver(name) or []
            return [
                pid
                for brand in expanded
                if (pid := name_to_id.get(brand.strip().lower()))
            ]

        id_to_label = {
            p["value"]: p["label"]
            for p in products
            if p.get("value") and p.get("label")
        }

        updates: dict = {}
        if not facts.get("product_ids"):
            ids: list[str] = []
            labels: dict[str, str] = {}
            for name in facts.get("brands") or []:
                for pid in _ids_for(name):
                    if pid not in ids:
                        ids.append(pid)
                    labels.setdefault(pid, id_to_label.get(pid) or name)
            if ids:
                updates["product_ids"] = ids
                # Own label for each resolved id, straight from this same catalog read —
                # crm.py's get_form needs it to backfill the field's options entry for a
                # product that resolves here but has no matching CRM/rep-catalog options
                # entry by the time the envelope is built (see
                # _embed_extracted_product_labels), so a freshly-discussed product never
                # renders (and is stuck showing) as a bare Crm id.
                updates["product_labels"] = labels
        brand_notes = facts.get("brand_notes") or {}
        if brand_notes:
            notes: dict = {}
            for name, note in brand_notes.items():
                if not note:
                    continue
                for pid in _ids_for(name):
                    notes.setdefault(pid, note)  # first note wins if ids collide
            if notes:
                updates["product_notes"] = notes
        # MSL-only: each medical_discussions[] entry names its own product by
        # brand name (not a combo/acronym mention in practice, but _ids_for
        # handles that too) — resolve it to a product id the same way, reusing
        # this same rep-detailing-priority catalog rather than a second lookup.
        medical_discussions = facts.get("medical_discussions") or []
        if medical_discussions:
            resolved_discussions = []
            for entry in medical_discussions:
                entry = dict(entry)
                if not entry.get("product_id"):
                    ids = _ids_for(entry.get("product_name") or "")
                    entry["product_id"] = ids[0] if ids else None
                resolved_discussions.append(entry)
            updates["medical_discussions"] = resolved_discussions
        return {**facts, **updates} if updates else facts

    async def _resolve_medical_discussion_categories(
        self, tenant: str, facts: dict
    ) -> dict:
        """MSL-only: resolve each medical_discussions[] entry's free-text
        category_label/topic_label (an LLM's own description of the discussion,
        from session_extract_msl.json) to the real, live Salesforce Category
        (Product_Strategy_vod__c)/Topic (Product_Tactic_vod__c) ids the rep's
        own dropdown would show for that product — the exact same live SOQL
        crm.py's get_field_options route already calls (reads.product_strategies/
        product_tactics), just batched once here instead of once per FE
        keystroke. Both adapter methods already degrade to an offline fallback
        list internally on any read failure (never raise), so no extra
        try/except is needed here.

        Always assigns the single best fuzzy match whenever the live/fallback
        picklist returns at least one option, regardless of match confidence —
        an explicit product decision (see _best_match's docstring), not a
        cutoff/confidence gate."""
        entries = facts.get("medical_discussions") or []
        if not entries:
            return facts
        reads = self._reads(tenant)

        # Category's option SET depends on discussion_type (Proactive only
        # offers "Company Initiative"; Reactive offers the rest) — group by it
        # so each entry only ever matches against the options its own type
        # would actually show, rather than the union of both.
        ids_by_type: dict[str, set] = {}
        for e in entries:
            pid = e.get("product_id")
            if pid:
                ids_by_type.setdefault(
                    (e.get("discussion_type") or "").lower(), set()
                ).add(pid)
        strategies: dict[str, list[dict]] = {}
        for dtype, pids in ids_by_type.items():
            strategies.update(
                await reads.product_strategies(sorted(pids), dtype or None)
            )

        resolved: list[dict] = []
        category_ids: set[str] = set()
        for e in entries:
            e = dict(e)
            match = _best_match(
                e.get("category_label"), strategies.get(e.get("product_id")) or []
            )
            e["category_id"] = match["value"] if match else None
            if e["category_id"]:
                category_ids.add(e["category_id"])
            resolved.append(e)

        tactics = (
            await reads.product_tactics(sorted(category_ids)) if category_ids else {}
        )
        for e in resolved:
            match = _best_match(
                e.get("topic_label"), tactics.get(e.get("category_id")) or []
            )
            e["topic_id"] = match["value"] if match else None

        return {**facts, "medical_discussions": resolved}

    async def _resolve_accounts(self, tenant: str, facts: dict) -> dict:
        """Map the session's attendee HCP ids (MDM) → CRM account ids (best-effort).

        An id with no mapping is DROPPED, not passed through — an unmapped MDM id
        (e.g. "27261739") isn't a valid Salesforce Id, and using it as one sends
        every downstream CRM read (account_enrichment, addresses_for_account,
        site_for_account) on a doomed request that retries with backoff before
        failing (real cost seen live: ~20s of wasted latency for one unresolved
        HCP). Leaving the field unresolved is the correct "we don't know yet"
        signal — the rep can still pick the account manually in the form.
        ``_resolve_hcp`` below tries the cheap DB mapping first and only falls
        back to a single, targeted live SOQL lookup (by external id, not a
        chain of retries against a fake Salesforce id) when that's missing —
        so a genuinely unmapped id still resolves instead of silently dropping,
        and self-heals the mapping table for next time (a real, ongoing gap —
        see rep_hcp_hco_via_external_crm_mappings.md's ~15-20% unmapped rate).

        The FIRST attendee is always the primary — the ``account`` field is
        ``first_is_primary=True``, so whatever ends up first in the returned
        ``attendee_account_ids`` becomes the form's primary, regardless of what
        ``account_id`` says. Dropping unresolved ids must never silently shift a
        LATER attendee into that first slot just because the true primary's id
        didn't resolve — that would prefill/lock the WRONG account as primary
        (and enrich the wrong HCP) with no indication anything was wrong. So if
        the primary itself is unmapped, the whole attendee list is dropped (same
        as nothing resolving at all) rather than silently promoting someone
        else — the rep re-adds attendees manually in that case."""
        if not self._identity:
            return facts
        attendees = list(facts.get("attendee_account_ids") or [])
        if not attendees and facts.get("account_id"):
            attendees = [facts["account_id"]]
        if not attendees:
            return facts
        resolved_by_position = [await self._resolve_hcp(tenant, a) for a in attendees]
        if not resolved_by_position[0]:  # the true primary didn't resolve
            return {**facts, "attendee_account_ids": None, "account_id": None}
        resolved = [r for r in resolved_by_position if r]
        dropped = len(attendees) - len(resolved)
        if dropped:
            logger.warning(
                f"prefill: dropped {dropped} non-primary attendee id(s) that "
                f"never resolved (mapping miss + live fallback both failed) "
                f"out of {len(attendees)}"
            )
        return {**facts, "attendee_account_ids": resolved, "account_id": resolved[0]}

    async def _resolve_hcp(self, tenant: str, hcp_id: str) -> str | None:
        return await self._resolve_and_self_heal(tenant, "HCP", hcp_id, is_hcp=True)

    async def _resolve_hco(self, tenant: str, facts: dict) -> dict:
        """An explicit account-level HCO (MDM id) → its CRM account id. Sets
        ``hco_account_id`` (the value the ``hco`` field + Call Type read), so an
        account call prefills the org even with a single attendee. No-op when the
        extract names no HCO or one is already set. Same mapping-first + live-
        fallback + self-heal as ``_resolve_hcp``."""
        hco = facts.get("hco_mdm_id")
        if not hco or facts.get("hco_account_id") or not self._identity:
            return facts
        resolved = await self._resolve_and_self_heal(
            tenant, "HCO", str(hco), is_hcp=False
        )
        return {**facts, "hco_account_id": resolved} if resolved else facts

    async def _resolve_and_self_heal(
        self, tenant: str, entity_type: str, acme_id: str, is_hcp: bool
    ) -> str | None:
        """external_crm_mappings first; on a miss, one live SOQL lookup by
        external id (never a chain of retries against a fake Salesforce id —
        see ``_resolve_accounts``'s docstring), self-healing the mapping table
        on success so future prefills skip the live round-trip entirely."""
        try:
            mapping = self._identity.mapping_by_acme_id(entity_type, acme_id)
            provider_id = (mapping or {}).get("provider_id")
            if provider_id:
                return provider_id
        except Exception as exc:
            logger.warning(
                f"prefill: {entity_type} mapping lookup failed for {acme_id}: {exc}"
            )

        try:
            resolved = await self._reads(tenant).account_by_external_id(
                acme_id, is_hcp
            )
        except Exception as exc:
            logger.warning(
                f"prefill: {entity_type} live fallback lookup failed for "
                f"{acme_id}: {exc}"
            )
            return None
        if not resolved:
            return None
        try:
            self._identity.upsert_mapping(
                entity_type=entity_type,
                acme_id=acme_id,
                provider_id=resolved["account_id"],
                provider_name=resolved.get("name"),
                tenant=tenant,
            )
        except Exception as exc:
            logger.warning(
                f"prefill: self-heal upsert failed for {entity_type} "
                f"{acme_id}: {exc}"
            )
        return resolved["account_id"]
