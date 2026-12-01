"""Map a session's metadata → prefill facts for the v2 CRM form.

Pure: turns ``SessionService.get_session_metadata`` output (the conversation-
extracted post-call data) into the generic ``facts`` dict that ``BuildPrefill``
consumes. Best-effort — the OS form always renders its full field set, so any
fact we can't derive here simply leaves that field empty for the rep to fill
(never dropped). Tenant-specific value mapping (facts → field ids) stays in the
tenant ``prefill`` mapper.

Follow-ups (leave the field empty until wired): resolving the CRM ``Account_vod__c``
id from the session HCP's MDM id (via the identity resolver), mapping
``mode_of_interaction`` → the Crm channel picklist value, and resolving
discussed brands → catalog product ids.

Copied from ``integrations/v2/application/session_facts.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from typing import Any

from libs.utils.datetime_helpers import combine_date_time

# Keys a session HCP record may carry for its id. MDM/OneKey id first — that's the
# canonical key the CRM mapping (external_crm_mappings.acme_id) resolves to an
# account id (BuildPrefill); an already-resolved CRM account id is the fallback.
# Corp/site ids are a last resort (not the mapping key). Matches the shared session
# HCP shape (`hcp_mdm_id`, `hcp_corp_id`, `hcp_site_id`, `hcp_name`, `hcp_specialty`)
# AND the ClientA post-call pipeline shape (`clienta_id`, `site_of_care_id`), where `clienta_id`
# is the HCP MDM/OneKey id under a different name.
_ACCOUNT_ID_KEYS = (
    "hcp_mdm_id",
    "mdm_id",
    "mdmId",
    "clienta_id",
    "External_ID_vod__c",
    "account_id",
    "accountId",
    "account_vod_id",
    "hcp_account_id",
    "hcpAccountId",
    "hcp_corp_id",
    "hcpCorpId",
)

# Keys a session HCP record may carry for its meeting site (a Crm Address
# External_ID that BuildPrefill resolves to an owning account). `hcp_site_id` is the
# shared shape; `site_of_care_id` is the ClientA post-call pipeline's name for the same.
_SITE_ID_KEYS = ("hcp_site_id", "site_of_care_id")


def _id_of(hcp: dict | None) -> str | None:
    for key in _ACCOUNT_ID_KEYS:
        value = (hcp or {}).get(key)
        if value:
            return str(value)
    return None


def extract(metadata: dict | None) -> dict[str, Any]:
    """Session metadata → generic prefill facts (only what we can derive)."""
    m = metadata or {}
    # All session HCPs become the attendee list (first = primary); the primary
    # also drives account enrichment in BuildPrefill.
    hcps = m.get("hcps") or []
    attendee_ids = [aid for aid in (_id_of(h) for h in hcps) if aid]
    duration = m.get("meeting_duration_minutes")
    return {
        "account_id": attendee_ids[0] if attendee_ids else None,
        "attendee_account_ids": attendee_ids or None,
        "call_datetime": combine_date_time(
            m.get("meeting_date"), m.get("meeting_start_time")
        ),
        "duration": str(duration) if duration is not None else None,
        "summary": m.get("conversation_summary"),
        # Raw interaction mode; the tenant prefill mapper maps it → the channel picklist.
        "mode_of_interaction": m.get("mode_of_interaction"),
        # Raw discussed brands (strings or {name}); the tenant prefill mapper
        # resolves these to catalog product ids (which then derive the call type).
        "brands": _brand_names(m.get("brands")),
        # The meeting site = the primary (first) HCP's site External_ID. BuildPrefill
        # resolves its owning account; if that's an HCO, it's a Group Detail there.
        "site_id": _primary_site(m.get("hcps")),
        # id (pre-CRM-resolution, same key space as attendee_ids) -> display name —
        # display-only (e.g. the per-product conversation note prefix); never used
        # for CRM writes. Dropped by BuildPrefill's account resolution otherwise,
        # so it's carried separately from attendee_account_ids.
        "hcp_names": _hcp_names(hcps) or None,
    }


def from_extract(payload: dict | None, metadata: dict | None = None) -> dict[str, Any]:
    """The canonical ``session_extracts`` payload → the same prefill-facts shape as
    ``extract`` (so it flows through BuildPrefill + the tenant mapper unchanged).

    Payload shape (per ``session_extract.json``): ``call{call_date, duration_minutes,
    mode_of_interaction}``, ``hcps[]{hcp_id, site_id, …}``, ``products[]{name, note,
    sentiment}``, ``discussions[]{hcp_ids[]{hcp_id}, product_names[]{name}, note}``,
    ``summary``. HCP/site ids are MDM ids — BuildPrefill resolves them to CRM
    accounts/addresses, exactly like the metadata path. ``discussions[]`` is the
    per-(HCP-set, product) breakdown — which product was discussed with which
    HCP(s) — for calls covering more than one HCP and/or product; it's carried
    through as normalized facts (``discussions``) for any consumer that needs the
    linkage rather than the flat ``brands``/``brand_notes`` lists alone. It doesn't
    change what's written to Crm (``Call2_Detail_vod__c`` has no per-attendee
    note — ``brand_notes`` remains the call-level rollup CRM actually stores).

    The extract carries no call time (and often no date). We deliberately do NOT
    fabricate a "now" default here: "the current moment" is inherently a
    CLIENT/browser-local concept (whoever is looking at the draft, wherever they
    physically are right now), not something the server can resolve — there is no
    server-side timezone (real, guessed, or hardcoded) that's correct for every
    viewer. A prior fix anchored the fallback to real UTC (fixing a container-
    timezone bug), and a *second* fix then converted that UTC anchor to a guessed
    rep timezone (fixing nothing — same class of bug, just moved). Both are gone:
    when the extract has no captured date/time, ``call_datetime`` is simply absent,
    and the required Call Date/Time fields default on the FE to the browser's own
    current local time (a standard, timezone-safe client-side default) — the rep
    can still edit either field."""
    p = payload or {}
    call = p.get("call") or {}
    hcps = p.get("hcps") or []
    if not p.get("crm_selection"):
        hcps = _recover_hcp_details(hcps, (metadata or {}).get("hcps") or [])
    products = p.get("products") or []
    discussions = p.get("discussions") or []
    account = p.get("account") or {}
    expense = p.get("expense") or {}

    attendee_ids = [str(h["hcp_id"]) for h in hcps if (h or {}).get("hcp_id")]
    duration = call.get("duration_minutes")
    # id (MDM/clienta id, pre-CRM-resolution) -> display name — for display-only prefill
    # text (e.g. the per-product conversation note prefix); never used for CRM
    # writes. Same id space as attendee_ids/discussions[].hcp_ids, so it stays a
    # valid lookup key regardless of whether/how BuildPrefill later resolves those
    # ids to CRM account ids.
    hcp_names = _hcp_names(hcps)
    brands = [pr["name"] for pr in products if (pr or {}).get("name")]
    # Per-product notes (brand name → note) so each detailed product prefills its own
    # discussion note, not one shared summary.
    brand_notes = {
        pr["name"]: pr["note"]
        for pr in products
        if (pr or {}).get("name") and (pr or {}).get("note")
    }
    # Per-(HCP-set, product) linkage, normalized to plain id/name lists (the raw
    # payload nests each as [{"hcp_id": …}] / [{"name": …}] so the id guardrail can
    # verify hcp_id like any other from_tool leaf) — e.g. "with Dr. A, discussed
    # RYBREVANT" vs. "with Dr. A and Dr. B together, discussed DARZALEX" stay
    # distinguishable, unlike the flat brands/brand_notes lists above.
    normalized_discussions = [
        {
            "hcp_ids": [
                str(h["hcp_id"])
                for h in (d or {}).get("hcp_ids") or []
                if (h or {}).get("hcp_id")
            ],
            "product_names": [
                n["name"]
                for n in (d or {}).get("product_names") or []
                if (n or {}).get("name")
            ],
            "note": (d or {}).get("note"),
        }
        for d in discussions
    ]
    primary = hcps[0] if hcps else {}
    primary_site = str(primary["site_id"]) if primary.get("site_id") else None
    # Date from the extract if present; time is never in the extract. No "now"
    # fallback for either — see the docstring above. A real captured date with no
    # time is passed through as a bare date (no "T"), NOT combined with a
    # fabricated midnight — the tenant mapper's ``call_datetime.partition("T")``
    # then yields a real ``call_date`` with an empty ``call_time``, so the rep
    # sees their actual captured date and the FE defaults just the time to its own
    # browser-local "now" (rather than a misleading literal midnight). When
    # there's no date at all, ``call_datetime`` is left absent entirely and the FE
    # defaults both fields.
    call_datetime = call.get("call_date") or None
    return {
        "account_id": attendee_ids[0] if attendee_ids else None,
        "attendee_account_ids": attendee_ids or None,
        "call_datetime": call_datetime,
        "duration": str(duration) if duration is not None else None,
        "summary": p.get("summary"),
        "mode_of_interaction": call.get("mode_of_interaction"),
        "brands": brands or None,
        "brand_notes": brand_notes or None,
        "discussions": normalized_discussions or None,
        "hcp_names": hcp_names or None,
        "site_id": primary_site,
        # site of care name (e.g. "Mount Jewett Oncology - 18 W Main St") — used to
        # match the account's addresses when the id doesn't map to a Crm address.
        "site_name": primary.get("site_name"),
        # An account-level call names its HCO explicitly (MDM id) — BuildPrefill
        # resolves it to the CRM account so the HCO field prefills and the Call Type
        # becomes Group Detail even for a single attendee. Absent for HCP-only calls.
        "hco_mdm_id": (str(account["hco_id"]) if account.get("hco_id") else None),
        # An expense the rep explicitly mentioned (e.g. a meal) — absent unless named.
        "expense_type": expense.get("type"),
        "expense_amount": (
            str(expense["amount"]) if expense.get("amount") is not None else None
        ),
        # MSL-only fields — simply absent from the OS/FRM extraction schema's
        # payload, so no persona branching is needed here; the tenant prefill
        # mapper decides what to do with them.
        "interaction_type": call.get("interaction_type"),
        "call_origination": call.get("call_origination"),
        "joint_interaction_with_commercial": call.get(
            "joint_interaction_with_commercial"
        ),
        "medical_discussions": _normalize_medical_discussions(
            p.get("medical_discussions")
        ),
    }


def _recover_hcp_details(hcps: list, metadata_hcps: list) -> list:
    """Fill missing identity fields from an unambiguous session match.

    Never match by position: the summary and extract can reorder attendees.
    CRM selections bypass this recovery so removed attendees stay removed.
    """
    recovered = []
    for hcp in hcps:
        hcp = dict(hcp or {})
        hid = hcp.get("hcp_id")
        name = (hcp.get("hcp_name") or "").strip().casefold()
        matches = [
            m
            for m in metadata_hcps
            if isinstance(m, dict)
            and (
                (hid and _id_of(m) == str(hid))
                or (
                    not hid
                    and name
                    and (m.get("hcp_name") or "").strip().casefold() == name
                )
            )
        ]
        if len(matches) == 1:
            match = matches[0]
            if not hid and _id_of(match):
                hcp["hcp_id"] = _id_of(match)
            if not hcp.get("hcp_name") and match.get("hcp_name"):
                hcp["hcp_name"] = match["hcp_name"]
        recovered.append(hcp)
    return recovered


def _primary_site(hcps: list | None) -> str | None:
    for hcp in hcps or []:  # only the primary (first) HCP's site
        for key in _SITE_ID_KEYS:
            site = (hcp or {}).get(key)
            if site:
                return str(site)
        return None
    return None


def _hcp_names(hcps: list | None) -> dict[str, str]:
    """{hcp_id: hcp_name} for every session HCP that carries both — the ``extract``
    shape's id (``_id_of``) or the canonical extract's raw ``hcp_id``, whichever
    this payload uses. Display-only; never a CRM identifier."""
    names: dict[str, str] = {}
    for hcp in hcps or []:
        hcp = hcp or {}
        name = hcp.get("hcp_name")
        hid = hcp.get("hcp_id") or _id_of(hcp)
        if hid and name:
            names[str(hid)] = name
    return names


# The LLM's human-readable discussion_type ("Proactive MUN") -> the exact
# lowercase snake_case value msl_form.py / MedicalDiscussions.tsx (strict
# `===` match, no case-folding) / composite/medical_discussion.py's
# RECORD_TYPE_DEVNAMES dict (also lowercase-keyed) all require. No
# "scientific journey" entry — that's not a distinct discussion_type
# (iConnect has no such section); the schema only ever asks the LLM to tag
# "Proactive"/"Reactive"/"Proactive MUN" and separately fill the alignment
# fields (see session_extract_msl.json) when applicable. An unrecognized
# stray value (e.g. a stale "Scientific Journey" tag) is dropped below,
# same as any other unrecognized value.
_DISCUSSION_TYPE_MAP = {
    "proactive": "proactive",
    "reactive": "reactive",
    "proactive mun": "proactive_mun",
}


def _normalize_discussion_type(raw: str | None) -> str | None:
    """None for anything unrecognized (incl. blank) — the caller drops the
    whole entry rather than writing a discussion_type nothing downstream
    matches (confirmed live: a mismatched value made every auto-populated
    Medical Discussion entry invisible on the form, regardless of type)."""
    return _DISCUSSION_TYPE_MAP.get((raw or "").strip().lower())


def _normalize_medical_discussions(entries: list | None) -> list[dict] | None:
    """MSL-only: the extract's ``medical_discussions[]`` → plain dicts (category_id/
    topic_id are resolved later, from these labels, by BuildPrefill — this is a
    pure pass-through/hygiene step, no I/O). Drops any entry whose
    discussion_type is missing or unrecognized (nothing to write a Medical
    Discussion record for). The 4 Proactive-MUN-only fields and the 4
    Scientific-Journey-only alignment fields are simply None when not
    applicable — msl_prefill.py downgrades a Proactive MUN entry to plain
    "proactive" when the rep's own franchise doesn't enable it, and clears
    the 4 alignment fields the same way when Heme isn't enabled, so stray
    values are harmless here too."""
    out = []
    for entry in entries or []:
        entry = entry or {}
        discussion_type = _normalize_discussion_type(entry.get("discussion_type"))
        if not discussion_type:
            continue
        out.append(
            {
                "discussion_type": discussion_type,
                "product_name": entry.get("product_name"),
                "category_label": entry.get("category_label"),
                "topic_label": entry.get("topic_label"),
                "hcp_question": entry.get("hcp_question"),
                "verbal_response": bool(entry.get("verbal_response")),
                # Proactive MUN-only.
                "starting_hcp_education": entry.get("starting_hcp_education"),
                "hcp_educational_journey": entry.get("hcp_educational_journey"),
                "unmet_need_drivers": entry.get("unmet_need_drivers"),
                "content_needs": entry.get("content_needs"),
                # Heme-only alignment fields — live on a plain Proactive
                # entry, not a separate discussion_type (see msl_form.py).
                "treatment_implementation": entry.get("treatment_implementation"),
                "clinical_benefit": entry.get("clinical_benefit"),
                "therapeutic_landscape": entry.get("therapeutic_landscape"),
                "ae_management": entry.get("ae_management"),
            }
        )
    return out or None


def _brand_names(brands: list | None) -> list[str]:
    """Normalize the session's brands to a flat name list (drops blanks/dupes)."""
    names: list[str] = []
    for brand in brands or []:
        name = brand if isinstance(brand, str) else (brand or {}).get("name")
        if name and name not in names:
            names.append(name)
    return names
