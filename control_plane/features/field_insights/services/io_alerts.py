"""Reads for the IO Alerts / Insight Summary screens.

Unlike AlertService (which is a live pull from the alert source and never touches
Postgres), these read the `alerts` table -- the rows landed there by the
DDS + iConnect pipeline. The two categories are distinguished by
alert_type: 'alert' vs 'insight_summary'.

Rep scoping: alerts.rep_user_id holds a users.id UUID as a string, so every
query joins users and filters on provider_user_id (the rep's email). That is
the same match production's get_super_summaries.py uses --
LOWER(u.provider_user_id) = LOWER(:email) -- so a rep sees exactly their own
rows.

Copied from ``alerts/services/io_alert_service.py``. Changes: the queries run
through ``IOAlertRepository`` (same SQL text; services may not use SQLAlchemy)
on an ``async_transaction()`` session instead of ``AsyncSessionLocal()``. The
client's account-level rules and the user seeder are still the old client code
until the client packs move (phase 10).
"""

import asyncio
import functools
from typing import Optional

from libs.data_models.alerts.io_alert_models import (
    IOAlertItem,
    IOAlertListResponse,
    IOEntity,
    IOInsightSummary,
    IOInsightSummaryGroup,
    IOInsightSummaryListResponse,
)
from libs.logging.logging import get_logger

from control_plane.database.engine import async_transaction
from control_plane.features.call_logging.extension_points import CrmV2Pack
from control_plane.features.field_insights.repositories.io_alerts import (
    IOAlertRepository,
)
from control_plane.tenancy import get_extensions

logger = get_logger(__name__)


def _persona_code(tenant: str, provider_user_id: str) -> str:
    """The acting rep's persona code, from the tenant's user-seeder cache.

    Mirrors hcp_directory.services.alignments_live_service._persona_code.
    Duplicated rather than imported so two feature modules don't couple; it
    belongs in libs/ once a second caller outside hcp_directory exists.

    NOT users.persona -- that column is empty in every environment (0 of 183
    on dev). The seeder cache is the real source, keyed by the same
    provider_user_id the rep scoping already uses.

    Returns "" when unresolvable, which the caller treats as "no filter".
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
        logger.warning(
            "[io_alerts] persona lookup failed for %s: %s", provider_user_id, e
        )
        return ""


# ── Persona -> OPAL levels the persona may SEE ──────────────────────────────
#
# THE authoritative mapping for this endpoint, given by the product owner
# (2026-09-19) and matching the OPAL hierarchy deck:
#
#     OS   -> L0 (and L2 L3 for this use case)     TLL  -> L0
#     MSL  -> L0                                   KAM  -> L4/L5
#     FRM  -> L2/L3                                CTEL -> L2/L3
#     OCE  -> L2/L3                                ABS  -> L2/L3
#     LMS  -> L2/L3
#
# Added 2026-09-21: PMAM and UBAM map to L4/L5, same as KAM -- they work the
# corporate tier, so no L0 either. NAM and ISD remain unspecified and are
# therefore left UNFILTERED; that is a known gap, not a decision.
#
# WHAT THE LEVELS ARE (OPAL provider hierarchy):
#     L0  HCPs -- healthcare professionals and their primary affiliation
#     L1  Outlet -- invoices of product sales and their ship-to location
#     L2  Site of Care -- healthcare sites other than hospitals (clinics, ...)
#     L3  Hospital
#     L4  Owner Subsidiary / Regional IDN
#     L5  IDN / Corporate Parent
#
# L0 IS NOT A PICKLIST VALUE. JJ_Account_Level__c holds L1-L5 only, and ZERO
# person accounts carry a level (0 of 17.9M in prod), so "sees L0" cannot be
# expressed as a level match -- it resolves to the row BEING a person account,
# i.e. entity_type = 'hcp'. That is why each entry below is (sees_hcp, levels)
# rather than a flat level tuple.
#
# L1 IS DELIBERATELY IN NOBODY'S SET. An Outlet is a ship-to/invoicing entity,
# not somewhere a field person details, so no persona is entitled to it and L1
# rows are correctly invisible to everyone.
#
# WHY THIS IS NOT account_levels.PERSONA_LEVELS OR step2_engine.
# ACCOUNT_BASED_ROLES -- both are near-misses for this endpoint and using
# either reintroduces a bug:
#   * PERSONA_LEVELS gives msl and tll (L2, L3). It collapses L0 away on
#     purpose ("the L0 part is satisfied by the HCP listing itself"), which is
#     sound for the directory -- one entity_type per call -- but wrong here,
#     where HCP and account rows come back in ONE list.
#   * ACCOUNT_BASED_ROLES omits FRM, which is not a heme role, so FRM would be
#     shown HCPs the mapping above excludes.
#
# Personas absent here (NAM, ISD) have no specified entitlement and are left
# UNFILTERED rather than guessed at.


@functools.cache
def persona_visibility() -> dict[str, tuple[bool, tuple[str, ...]]]:
    """Persona code (upper, as the seeder returns it) -> (sees HCP rows, account
    levels). The levels (OPAL) come from the deployment's client pack (every
    client reads the same levels, as before; built on first use instead of at
    import)."""
    account_levels = get_extensions().get(CrmV2Pack).account_levels()
    _L2 = account_levels.L2_CLINICS_GROUP_PRACTICE
    _L3 = account_levels.L3_HOSPITAL
    _SITES = (_L2, _L3)
    _CORPORATE = (account_levels.L4_OWNER_SUBSIDIARY, account_levels.L5_IDN)
    return {
        "OS": (True, _SITES),
        "MSL": (True, ()),
        "TLL": (True, ()),
        "FRM": (False, _SITES),
        "OCE": (False, _SITES),
        "CTEL": (False, _SITES),
        "ABS": (False, _SITES),
        "LMS": (False, _SITES),
        "KAM": (False, _CORPORATE),
        "PMAM": (False, _CORPORATE),
        "UBAM": (False, _CORPORATE),
    }


async def _level_clause(tenant: str, email: str, params: dict) -> str:
    """SQL fragment restricting rows to what the acting persona may see.

    Territory alignment and OPAL level are INDEPENDENT axes -- a territory
    holds entities at every level and several personas cover the same
    territory -- so joining on territory alone shows a KAM the L2 clinics in
    their patch and an MSL the corporate parents. This is that second axis.

    An unmapped or unresolvable persona returns "" (no filter): a rep the
    seeder has not caught up with sees an unfiltered list rather than an empty
    screen. A persona IN the map with no entitlement for a row type is a real
    exclusion, not a fallback.

    Levels are bound as individual params rather than `= ANY(:levels)` so this
    does not depend on how the driver adapts Python lists to Postgres arrays.
    """
    persona = await asyncio.to_thread(_persona_code, tenant, email)
    entry = persona_visibility().get((persona or "").strip().upper())
    if entry is None:
        return ""
    sees_hcp, levels = entry

    terms: list[str] = []
    if sees_hcp:
        terms.append("a.entity_type = 'hcp'")
    if levels:
        keys = [f"lvl{i}" for i in range(len(levels))]
        params.update(dict(zip(keys, levels)))
        placeholders = ", ".join(f":{k}" for k in keys)
        terms.append(
            "(a.entity_type = 'account' AND "
            f"a.attributes->>'account_level' IN ({placeholders}))"
        )
    if not terms:
        # Mapped persona entitled to nothing -- should not occur with the table
        # above, but must exclude rather than silently admit everything.
        return " AND FALSE"
    return " AND (" + " OR ".join(terms) + ")"


# Whitelisted so the sort param can never reach SQL as raw text.
ALERT_SORT_COLUMNS = {
    "expiry_date": "a.expiry_date",
    "created_at": "a.source_created_at",
    "title": "a.title",
}
SUMMARY_SORT_KEYS = {"updated_at", "summary_count", "name"}

CATEGORY_ALERT = "alert"
CATEGORY_INSIGHT = "insight_summary"

_ALERT_FIELDS = """
    a.id::text                AS id,
    a.external_ref,
    a.title,
    a.body,
    a.reason_for_alert,
    a.alert_sync_status,
    a.expiry_date,
    a.source_created_at,
    a.entity_type,
    a.account_name,
    a.hcp_name,
    a.attributes
"""

_REP_SCOPE = """
    FROM alerts a
    JOIN users u ON u.id::text = a.rep_user_id
    WHERE LOWER(u.provider_user_id) = LOWER(:email)
      AND a.alert_type = :category
"""

# alert_type='alert' is not exclusive to us -- the pre-existing AIDA flow writes
# rows under the same value. Every row this pipeline lands has alert_sync_status
# set (Active/Completed/Dismissed/Expired) and AIDA's never do, so this isolates
# the IO Alerts feed without needing a new discriminator column. Summaries don't
# use the column at all, hence the alerts path only.
_IO_ALERTS_ONLY = " AND a.alert_sync_status IS NOT NULL"

# Hide alerts whose expiry has passed.
#
# Keyed on alert_sync_status, which the pipeline derives with expiry as the
# OUTER gate -- 'Expired' means expn_dt has passed and nothing else does, so
# `<> 'Expired'` is exactly "not expired". Completed / Dismissed / Active are
# all live sub-states and remain visible.
#
# The value is frozen at fetch time rather than evaluated per request, so an
# alert that expires between runs stays visible until the next one. The
# pipeline runs DAILY and upserts, so that window is under a day and an alert
# is valid through its expiry date anyway.
#
# NULL alert_sync_status cannot reach here -- _IO_ALERTS_ONLY already requires
# it to be set, which is what distinguishes this feed from the AIDA rows.
_NOT_EXPIRED = " AND a.alert_sync_status <> 'Expired'"


FRM_SOURCE = "frm"


def _alert_status(row) -> Optional[str]:
    """The source system's own status, or None where the source has none.

    The FRM/WithMe feed has NO status concept -- no completion, dismissal or
    expiry flags, and nothing in the file says anything about state. Its rows
    nonetheless carry a literal 'Active' in `alert_sync_status`, because that
    column doubles as this feed's discriminator: every IO query gates on
    `alert_sync_status IS NOT NULL` (_IO_ALERTS_ONLY), so a NULL would make
    the row invisible rather than merely unfiltered.

    That literal is a storage requirement, not information. Returning it would
    assert something the source never told us -- a reader cannot tell this
    'Active' (always, on every FRM row) from a DDS 'Active' (one of four real
    states). So it is nulled at the boundary: the COLUMN carries visibility,
    the FIELD carries what the source actually said.

    Null is already how this API reports absence everywhere else -- expiry_date
    and created_at are null for FRM for the same reason -- so clients need no
    FRM-specific branch, just their existing null handling.
    """
    if (row.get("attributes") or {}).get("source") == FRM_SOURCE:
        return None
    return row.get("alert_sync_status")


def _iso(value) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _format_address(attrs: dict) -> Optional[str]:
    """One-line address from the parts, skipping whatever is missing.

    Built here rather than stored pre-joined so the FE can also use the
    individual components, and so a partial address (no street, say) still
    renders as much as exists instead of collapsing to null.
    """
    street = ", ".join(
        p for p in (attrs.get("addr_line_1"), attrs.get("addr_line_2")) if p
    )
    city_state = " ".join(p for p in (attrs.get("state"), attrs.get("zip")) if p)
    tail = ", ".join(p for p in (attrs.get("city"), city_state) if p)
    full = ", ".join(p for p in (street, tail) if p)
    return full or None


def _entity(row: dict) -> IOEntity:
    """Build the entity block from a row's columns + attributes JSON."""
    attrs = row.get("attributes") or {}
    city = attrs.get("city")
    state = attrs.get("state")
    location = ", ".join(p for p in (city, state) if p) or None
    entity_type = row.get("entity_type")
    return IOEntity(
        type=entity_type,
        name=row.get("hcp_name") if entity_type == "hcp" else row.get("account_name"),
        location=location,
        specialty=attrs.get("specialty"),
        account_level=attrs.get("account_level"),
        address=_format_address(attrs),
        address_line_1=attrs.get("addr_line_1"),
        address_line_2=attrs.get("addr_line_2"),
        city=city,
        state=state,
        postal_code=attrs.get("zip"),
        clienta_id=(str(attrs["clienta_id"]) if attrs.get("clienta_id") is not None else None),
        territory=attrs.get("territory"),
    )


class IOAlertService:
    @staticmethod
    async def list_alerts(
        email: str,
        *,
        status: Optional[str] = None,
        sort: str = "expiry_date",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
        category: str = CATEGORY_ALERT,
        tenant: str = "",
        include_expired: bool = False,
    ) -> IOAlertListResponse:
        sort_column = ALERT_SORT_COLUMNS.get(sort, ALERT_SORT_COLUMNS["expiry_date"])
        direction = "ASC" if str(order).lower() == "asc" else "DESC"
        params = {
            "email": email,
            "category": category,
            "limit": limit,
            "offset": offset,
        }
        if status:
            params["status"] = status
        # Asking for status=Expired IS asking to see expired rows, so it
        # implies include_expired. Without this the two predicates contradict
        # (`<> 'Expired'` AND `= 'Expired'`) and the endpoint returns an empty
        # page for a documented filter value -- a silent dead end rather than
        # an error.
        wants_expired = (status or "").strip().lower() == "expired"
        hide_expired = not (include_expired or wants_expired)
        status_clause = (
            _IO_ALERTS_ONLY
            + (_NOT_EXPIRED if hide_expired else "")
            + (" AND a.alert_sync_status = :status" if status else "")
            + await _level_clause(tenant, email, params)
        )

        async with async_transaction() as db:
            repo = IOAlertRepository(db)
            total = (
                await repo.scalar(
                    f"SELECT count(*) {_REP_SCOPE}{status_clause}", params
                )
                or 0
            )

            rows = await repo.rows(
                f"SELECT {_ALERT_FIELDS} {_REP_SCOPE}{status_clause} "
                f"ORDER BY {sort_column} {direction} NULLS LAST, a.id "
                "LIMIT :limit OFFSET :offset",
                params,
            )

        items = [
            IOAlertItem(
                id=row["id"],
                external_ref=row.get("external_ref"),
                title=row.get("title"),
                body=row.get("body"),
                reason_for_alert=row.get("reason_for_alert"),
                status=_alert_status(row),
                expiry_date=_iso(row.get("expiry_date")),
                created_at=_iso(row.get("source_created_at")),
                priority_score=(
                    str((row.get("attributes") or {}).get("acct_prty_scor"))
                    if (row.get("attributes") or {}).get("acct_prty_scor") is not None
                    else None
                ),
                brand=(row.get("attributes") or {}).get("brand"),
                source=(row.get("attributes") or {}).get("source"),
                entity=_entity(row),
            )
            for row in rows
        ]
        logger.info(
            "[io_alerts] email=%s category=%s total=%s returned=%s",
            email,
            category,
            total,
            len(items),
        )
        return IOAlertListResponse(
            total=total,
            returned=len(items),
            limit=limit,
            offset=offset,
            items=items,
        )

    @staticmethod
    async def list_insight_summaries(
        email: str,
        *,
        sort: str = "updated_at",
        order: str = "desc",
        limit: int = 50,
        offset: int = 0,
        tenant: str = "",
    ) -> IOInsightSummaryListResponse:
        """Summaries grouped by entity.

        Grouped in Python rather than SQL: a rep's book is small (tens of
        entities), and the group needs the full nested summary list anyway, so
        one query plus an in-memory group beats a windowed query per entity.
        """
        params = {"email": email, "category": CATEGORY_INSIGHT}
        level_clause = await _level_clause(tenant, email, params)

        async with async_transaction() as db:
            rows = await IOAlertRepository(db).rows(
                f"SELECT {_ALERT_FIELDS}, a.io_summary_modified_dt "
                f"{_REP_SCOPE}{level_clause} "
                "ORDER BY a.io_summary_modified_dt DESC NULLS LAST, a.id",
                params,
            )

        groups: dict[tuple, IOInsightSummaryGroup] = {}
        for row in rows:
            entity = _entity(row)
            key = (entity.type, (entity.name or "").lower(), entity.clienta_id)
            summary = IOInsightSummary(
                id=row["id"],
                # No title in the source, and bodies are deliberately not split
                # on their "[IO] ... SUPER SUMMARY" headings -- see Gap 5.
                title=None,
                body=row.get("body"),
                updated_at=_iso(row.get("io_summary_modified_dt")),
            )
            group = groups.get(key)
            if group is None:
                groups[key] = IOInsightSummaryGroup(
                    entity=entity,
                    summary_count=1,
                    updated_at=summary.updated_at,
                    summaries=[summary],
                )
            else:
                group.summaries.append(summary)
                group.summary_count += 1
                # Rows arrive newest-first, so the first non-null wins.
                if group.updated_at is None:
                    group.updated_at = summary.updated_at

        ordered = list(groups.values())
        reverse = str(order).lower() != "asc"
        key_name = sort if sort in SUMMARY_SORT_KEYS else "updated_at"
        if key_name == "summary_count":
            ordered.sort(key=lambda g: g.summary_count, reverse=reverse)
        elif key_name == "name":
            ordered.sort(key=lambda g: (g.entity.name or "").lower(), reverse=reverse)
        else:
            ordered.sort(key=lambda g: g.updated_at or "", reverse=reverse)

        total = len(ordered)
        page = ordered[offset : offset + limit]
        logger.info(
            "[io_insight_summaries] email=%s entities=%s returned=%s",
            email,
            total,
            len(page),
        )
        return IOInsightSummaryListResponse(
            total=total,
            returned=len(page),
            limit=limit,
            offset=offset,
            items=page,
        )
