"""GetCalendar — the rep's CRM call-schedule calendar view.

Pulls every Call2 (all statuses) for the rep in the requested view window plus a
±buffer (default 7 days), then delegates status→colour / conflict / intersection
styling to the tenant (``<tenant>.crm_v2.calendar.decorate``) so the view is
server-driven. Orchestration only — SOQL/parsing is tenant-owned, owner
resolution is the planned-calls adapter's.

Copied from ``integrations/v2/application/get_calendar.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

import datetime
from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort
from control_plane.features.call_logging.domain.ports.planned_calls import (
    PlannedCallsPort,
)
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack

logger = get_logger(__name__)

ClientFactory = Callable[[ConnectionConfig], CrmClientPort]
PlannedCallsFactory = Callable[[str, CrmClientPort], PlannedCallsPort]

DEFAULT_BUFFER_DAYS = 7


class GetCalendar:
    def __init__(
        self,
        config: CrmConfigPort,
        client_factory: ClientFactory,
        planned_calls_factory: PlannedCallsFactory,
        buffer_days: int = DEFAULT_BUFFER_DAYS,
        record_url_fn: Callable[[str, str], str | None] | None = None,
    ):
        self._config = config
        self._client_factory = client_factory
        self._planned_calls_factory = planned_calls_factory
        self._buffer = buffer_days
        # (tenant, record_id) -> "View in CRM" deep-link (BuildRecordLink.execute).
        self._record_url_fn = record_url_fn

    async def execute(
        self,
        tenant: str,
        rep_email: str,
        view_start: str | None = None,
        view_end: str | None = None,
    ) -> dict:
        """{"start","end","events"[decorated]} for ``rep_email``. ``view_start`` /
        ``view_end`` (``YYYY-MM-DD``) are the FE's current view range; the query
        window extends ±``buffer_days`` around it. Best-effort: a read failure
        returns an empty event list rather than erroring the view."""
        start, end = self._window(view_start, view_end)
        events: list[dict] = []
        try:
            connection = self._config.get_connection(tenant)
            client = self._client_factory(connection)
            adapter = self._planned_calls_factory(tenant, client)
            events = await adapter.get_calendar_calls(rep_email, start, end)
        except Exception as exc:  # never 500 the calendar on a CRM read failure
            logger.warning(
                "[get_calendar] read failed for %s/%s: %s", tenant, rep_email, exc
            )
        self._flag_logged_via_app(tenant, events)
        decorated = self._decorate(tenant, events)
        self._add_record_urls(tenant, decorated)
        return {"start": start, "end": end, "events": decorated}

    def _flag_logged_via_app(self, tenant: str, events: list[dict]) -> None:
        """Set ``logged_via_app`` (+ ``session_id``/``session_status`` when one
        exists) on each event — True when OUR app actually submitted a note
        for it (a crm_call_records outbound row exists), regardless of the
        call's own CLIENTA_IO_Link stamp. A call the rep started from a real
        scheduled/planned Call2 (not one Harness originated) never gets that
        stamp even when its note WAS logged through the app — see
        ``calendar.decorate``'s ``_is_ours``, which only checks the stamp.
        ``session_id`` lets the FE offer "Continue call" (resume the existing
        session) instead of "Start Call" (which would create a NEW one) —
        without it the FE has no way to link back to a session that already
        covers this event, even knowing one exists via the boolean alone.
        One batched query for the whole event list (not one per event — a
        buffered calendar window can hold dozens of calls). Best-effort: a
        lookup failure just leaves every event's flag/session unset."""
        try:
            from control_plane.features.call_logging.services.stores import (
                crm_call_records as crm_call_records_repository,
            )
        except Exception:
            return
        # A merged group/HCO call event may have been logged via app against
        # ANY family member's Call2 Id (`member_call_ids`), not just the
        # master's own `call_id` — check the whole family.
        call_ids = sorted(
            {
                cid
                for e in events
                for cid in (e.get("member_call_ids") or [e.get("call_id")])
                if cid
            }
        )
        if not call_ids:
            return
        try:
            logging_sessions = (
                crm_call_records_repository.find_logging_sessions_for_external_call_ids(
                    tenant, call_ids
                )
            )
        except Exception as exc:
            logger.warning("[get_calendar] logged_via_app lookup failed: %s", exc)
            return
        for event in events:
            family_ids = event.get("member_call_ids") or [event.get("call_id")]
            matches = [
                logging_sessions[cid] for cid in family_ids if cid in logging_sessions
            ]
            event["logged_via_app"] = bool(matches)
            if matches:
                event["session_id"] = matches[0].get("session_id")
                event["session_status"] = matches[0].get("status")

    def _add_record_urls(self, tenant: str, events: list[dict]) -> None:
        """Attach each event's "View in CRM" deep-link (from the call's Crm Id) so
        the calendar can open the iConnect record directly."""
        if not self._record_url_fn:
            return
        for event in events:
            try:
                event["record_url"] = self._record_url_fn(tenant, event.get("call_id"))
            except Exception:
                event["record_url"] = None

    def _window(self, view_start: str | None, view_end: str | None) -> tuple[str, str]:
        today = datetime.date.today()
        vs = _to_date(view_start) or today
        ve = _to_date(view_end) or today
        start = (vs - datetime.timedelta(days=self._buffer)).isoformat()
        end = (ve + datetime.timedelta(days=self._buffer)).isoformat()
        return start, end

    def _decorate(self, tenant: str, events: list[dict]) -> list[dict]:
        try:
            module = crm_v2_pack(tenant).calendar()
            return module.decorate(events)
        except Exception as exc:  # no tenant styler → return raw events
            logger.warning("[get_calendar] no calendar styler for %s: %s", tenant, exc)
            return events


def _to_date(value: str | None) -> datetime.date | None:
    if not value:
        return None
    try:
        return datetime.date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None
