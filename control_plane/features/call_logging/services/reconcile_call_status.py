"""ReconcileCallStatus — keep our row's status in sync with the CRM.

A rep can change a call outside Harness: save here, then open iConnect and hit
Submit there. Our ``crm_call_records.status`` would then be stale (SAVED while the
CRM says Submitted_vod). On every form load with a known external_call_id we read
the live CRM status and, if it drifted, update our row so the form reflects reality
(e.g. a submitted call renders view-only).

Orchestration only: the status SOQL + parsing are tenant-owned; the crm→our-enum
mapping and the row write live in shared code. Best-effort — never blocks the form.

Copied from ``integrations/v2/application/reconcile_call_status.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.call_log import (
    CrmCallStatus,
    from_crm_status,
)
from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort

logger = get_logger(__name__)

_PROVIDER = "crm-salesforce"

# Statuses that are terminal at our level — the CRM won't move them back, so there's
# nothing to reconcile and we skip the live read entirely.
_TERMINAL = (CrmCallStatus.SUBMITTED,)


class ReconcileCallStatus:
    def __init__(
        self,
        config: CrmConfigPort,
        client_factory: Callable[[ConnectionConfig], CrmClientPort],
        soql_factory: Callable[..., str],
        parse_factory: Callable[[list], str | None],
        repo=None,
    ):
        self._config = config
        self._client_factory = client_factory
        # (session_id, external_call_id) -> status SOQL (tenant reads)
        self._soql = soql_factory
        self._parse = parse_factory  # records -> raw crm status (tenant reads)
        if repo is None:
            from control_plane.features.call_logging.services.stores import (
                crm_call_records as repo,
            )
        self._repo = repo

    async def execute(
        self, tenant: str, existing: dict, session_id: str | None = None
    ) -> str | None:
        """Read the live CRM status for ``existing`` and, if it differs from what we
        stored, update the row. Returns the current (possibly refreshed) OUR-enum
        status; on any failure returns the stored status unchanged (never blocks).

        ``session_id`` should be the CALLER's session id (the one asking to view
        this call), not necessarily ``existing.get("session_id")`` — a "confirmed
        planned call" row (an inbound link the rep never submitted from) has no
        owning session (``session_id`` is NULL there), so relying on
        ``existing["session_id"]`` alone silently skipped reconciliation forever
        for any session opened against an already-planned call, even after its
        status changed via a DIFFERENT session's submit. Falls back to
        ``existing.get("session_id")`` for callers that don't pass one."""
        stored = (existing or {}).get("status")
        session_id = session_id or (existing or {}).get("session_id")
        if not (existing and existing.get("external_call_id") and session_id):
            return stored
        # Already terminal at our level (submitted) → nothing can change it back; skip
        # the live read entirely.
        if stored in _TERMINAL:
            return stored
        try:
            connection = self._config.get_connection(tenant)
            client = self._client_factory(connection)
            # Pass the external_call_id so a call authored in iConnect (no Medforce
            # stamp) is matched by its real Id, not only our external-id prefix.
            records = await client.query(
                self._soql(session_id, existing.get("external_call_id"))
            )
            live_crm = self._parse(records)
            live = from_crm_status(live_crm)
            if not live or live == stored:
                return stored
            # Drift detected — persist the CRM's truth (keep the raw value too).
            meta = dict((existing.get("crm_metadata") or {}))
            meta["crm_status"] = live_crm
            self._repo.upsert_outbound(
                tenant,
                _PROVIDER,
                session_id,
                {"status": live, "crm_metadata": meta},
            )
            return live
        except Exception as e:  # never block the form
            logger.warning(
                "[reconcile_call_status] failed for %s: %s",
                (existing or {}).get("session_id"),
                e,
            )
            return stored
