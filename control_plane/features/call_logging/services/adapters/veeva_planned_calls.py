"""CrmPlannedCallsAdapter — PlannedCallsPort over the crm_v2 SDK transport.

Mirrors :class:`CrmReadsAdapter`: tenant-agnostic client/owner-resolution
logic lives here; the tenant-owned SOQL builder + parser
(``tenant_configs.<tenant>.crm_v2.reads_planned_calls``) are resolved
dynamically by tenant, the same convention ``CrmReadsAdapter`` uses for
``reads.py``.

Copied from ``integrations/v2/adapters/crm/planned_calls_adapter.py``.
Changes: imports point at this feature's copies (and connectors' recorded
copies); nothing else changed.
"""

from __future__ import annotations

import datetime
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm import soql
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.planned_calls import (
    PlannedCallsPort,
)
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack

logger = get_logger(__name__)

DEFAULT_WINDOW_DAYS = 7


class CrmPlannedCallsAdapter(PlannedCallsPort):
    def __init__(self, tenant: str, client: CrmClientPort):
        self._tenant = (tenant or "").strip().lower()
        self._client = client
        self._reads = crm_v2_pack(self._tenant).planned_call_reads()

    async def get_rep_schedule(
        self, rep_email: str, window_days: int = DEFAULT_WINDOW_DAYS
    ) -> str:
        owner_id = await self._resolve_owner_id(rep_email)
        if not owner_id:
            return (
                "Could not resolve your Crm user account — unable to look "
                "up your schedule."
            )

        today = datetime.date.today()
        start_date = (today - datetime.timedelta(days=window_days)).isoformat()
        end_date = (today + datetime.timedelta(days=window_days)).isoformat()

        records = await self._client.query(
            self._reads.planned_calls_soql(owner_id, start_date, end_date)
        )
        calls = self._reads.parse_planned_calls(records)
        return self._format_schedule(calls, window_days)

    async def get_calendar_calls(
        self, rep_email: str, start_date: str, end_date: str
    ) -> list[dict]:
        """Structured calendar events (every status) for the rep in
        ``[start_date, end_date]`` (``YYYY-MM-DD``). Empty list if the rep's Crm
        User can't be resolved. Styling/flags are applied downstream (tenant
        ``calendar.decorate``); this returns the raw parsed rows."""
        owner_id = await self._resolve_owner_id(rep_email)
        if not owner_id:
            return []
        records = await self._client.query(
            self._reads.calendar_calls_soql(owner_id, start_date, end_date)
        )
        events = self._reads.parse_calendar_calls(records)
        # Resolved separately (not via the main query above — Call2_vod__c's
        # Owner is a polymorphic User/Group relationship, so a User-only field
        # can't be selected through it there; see calendar_calls_soql). Every
        # event in this result shares the same owner_id, so one lookup covers
        # the whole page. Best-effort: a failed/unresolved lookup just leaves
        # every event's timezone at calendar.decorate's own default.
        owner_timezone = None
        if hasattr(self._reads, "owner_timezone_soql"):
            try:
                tz_rows = await self._client.query(
                    self._reads.owner_timezone_soql(owner_id)
                )
                owner_timezone = self._reads.parse_owner_timezone(tz_rows)
            except Exception as e:
                logger.warning(
                    "[planned_calls_adapter] owner timezone lookup failed for %s: %s",
                    owner_id,
                    e,
                )
        for event in events:
            event["owner_timezone"] = owner_timezone
        return events

    async def _resolve_owner_id(self, rep_email: str) -> str | None:
        """Rep email/username -> Crm ``User.Id``. Prefers the seeded,
        tenant-scoped REP mapping (no live round-trip); falls back to a SOQL
        lookup."""
        try:
            from control_plane.features.call_logging.services.stores.external_crm_mappings import (
                get_mapping_by_type_and_acme_id,
            )

            mapping = get_mapping_by_type_and_acme_id(
                "REP",
                rep_email.strip().lower(),
                "crm-salesforce",
                tenant=self._tenant,
            )
            if mapping and mapping.get("provider_id"):
                return mapping["provider_id"]
        except Exception as e:
            logger.warning(
                "[CrmPlannedCallsAdapter] REP mapping lookup failed for %s/%s: %s",
                self._tenant,
                rep_email,
                e,
            )

        try:
            rep_lit = soql.escape_literal(rep_email)
            rows = await self._client.query(
                "SELECT Id FROM User "
                f"WHERE Username LIKE '{rep_lit}%' OR Email LIKE '{rep_lit}%' LIMIT 1"
            )
            if rows:
                return rows[0].get("Id")
        except Exception as e:
            logger.warning(
                "[CrmPlannedCallsAdapter] owner lookup failed for %s/%s: %s",
                self._tenant,
                rep_email,
                e,
            )
        return None

    @staticmethod
    def _format_schedule(calls: list[dict[str, Any]], window_days: int) -> str:
        """XML so each call's real ``id`` travels with it in the tool-result
        text — the ``from_tool`` extraction guardrail (``libs.session_extract``)
        substring-matches against this text, so an id must appear here
        verbatim to survive extraction. The model must never speak an ``id``
        attribute aloud; it's for structured output only, not conversation."""
        today = datetime.date.today().isoformat()
        if not calls:
            return (
                f'<rep_schedule window_days="{window_days}" today="{today}">'
                f"No calls scheduled in the {window_days} days before or after "
                "today.</rep_schedule>"
            )

        rows = []
        for c in calls:
            attrs = {
                "id": c.get("call_id") or "",
                "date": c.get("call_date") or "",
                "datetime": c.get("call_datetime") or "",
                "status": (c.get("status") or "").replace("_vod", ""),
            }
            attr_str = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items() if v)
            children = "".join(
                f"<{tag}>{escape(str(c[key]))}</{tag}>"
                for tag, key in (
                    ("account_name", "account_name"),
                    ("account_mdm_id", "account_mdm_id"),
                    ("call_type", "call_type"),
                    ("call_channel", "call_channel"),
                    ("territory", "territory"),
                    ("brands", "brands"),
                    ("topics", "topics"),
                )
                if c.get(key)
            )
            rows.append(f"<call {attr_str}>{children}</call>")

        return (
            f'<rep_schedule window_days="{window_days}" today="{today}">'
            + "".join(rows)
            + "</rep_schedule>"
        )
