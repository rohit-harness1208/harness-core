"""Find the CRM v2 call linked to a session — shared by the CRM routes and the
conversations feature (through ``CallLogging``).

Copied from ``integrations/v2/application/lookup_existing_call.py``. Changes:
call records come from this feature's store (one transaction per call, as
before); the session's extract row comes from ``Conversations``.
"""

from libs.logging.logging import get_logger

from control_plane.features.call_logging.services.stores import (
    crm_call_records as crm_call_records_repository,
)
from control_plane.features.conversations import Conversations

logger = get_logger(__name__)


def lookup_existing_call(tenant: str, session_id: str) -> dict | None:
    """The session's outbound call-log row, or — when the session has never been
    saved/submitted — the inbound row for a scheduled CRM call the rep confirmed
    during the call (``session_extracts.payload.call.external_call_id``, backfilled
    into ``crm_call_records`` by ``libs.session_extract.runner``). Best-effort —
    never blocks the caller."""
    try:
        existing = crm_call_records_repository.find_existing_call(
            session_id=session_id, tenant=tenant
        )
        # A row without a confirmed external_call_id (e.g. a prior attempt that
        # failed before the CRM returned an id) isn't actually "an existing call" —
        # fall through to the confirmed-planned-call check either way.
        if existing and existing.get("external_call_id"):
            return existing
        return lookup_confirmed_planned_call(tenant, session_id) or existing
    except Exception as e:
        logger.warning("[lookup_existing_call] failed for %s: %s", session_id, e)
        return None


def lookup_confirmed_planned_call(tenant: str, session_id: str) -> dict | None:
    external_call_id = (
        ((lookup_session_extract(session_id) or {}).get("payload") or {}).get("call")
        or {}
    ).get("external_call_id")
    if not external_call_id:
        return None
    return crm_call_records_repository.find_existing_call(
        external_call_id=external_call_id, tenant=tenant, direction="inbound"
    )


def lookup_session_extract(session_id: str) -> dict | None:
    """The session's canonical extract row (best-effort — never blocks the caller)."""
    try:
        return Conversations().get_session_extract(session_id)
    except Exception as e:
        logger.warning("[lookup_session_extract] failed for %s: %s", session_id, e)
        return None
