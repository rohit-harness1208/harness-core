"""PlannedCallsPort — the rep's CRM call schedule the voice-agent tool depends on.

Separate from :class:`CrmReadsPort` — that port backs the call-submit flow;
this one backs a read-only voice-agent capability with its own tenant
dispatch (each tenant resolves its own SOQL/parsing module). Implemented by
the Crm planned-calls adapter.

Copied from ``integrations/v2/domain/ports/planned_calls.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod


class PlannedCallsPort(ABC):
    @abstractmethod
    async def get_rep_schedule(self, rep_email: str, window_days: int) -> str:
        """Voice-friendly, day-grouped summary of ``rep_email``'s CRM schedule
        (calls still Planned/Saved) for ``window_days`` before and after today."""

    @abstractmethod
    async def get_calendar_calls(
        self, rep_email: str, start_date: str, end_date: str
    ) -> list[dict]:
        """Structured calendar events (every status) for ``rep_email`` in
        ``[start_date, end_date]`` — backs the calendar view (vs the voice summary)."""
