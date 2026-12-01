"""Startup reconciliation of the durable trust state.

After a restart (or on a worker that starts beside the API) four things are
finished or checked, each safe to repeat and to run in two processes at once:

1. every approval and write stream is verified and its folded row repaired;
2. pending approvals past their expiry are marked expired;
3. decisions stored but not yet in the tool log (a crash between the two) are
   appended (``ApprovalService.heal``);
4. writes left ``accepted`` or ``may_have_applied`` are settled by the READ-BACK
   their operation declared, through the broker. Nothing is ever re-sent. A
   write younger than ``min_age_ms`` is skipped (a live process may still be
   sending it, and an early read-back could report "absent" before it lands);
   one without a declared read-back stays unsettled for a person.
"""

from __future__ import annotations

import asyncio
import dataclasses

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.domain.writes import WriteOutcome
from control_plane.agent.adaptive.ports import Clock
from control_plane.agent.adaptive.trust.approvals import ApprovalService
from control_plane.agent.adaptive.trust.ports import OutcomeLedger
from control_plane.agent.adaptive.trust.writes import WriteGuard

logger = get_logger(__name__)


@dataclasses.dataclass
class ReconcileReport:
    streams_verified: int = 0
    approvals_expired: int = 0
    approvals_healed: int = 0
    writes_seen: int = 0
    writes_too_young: int = 0
    writes_applied: int = 0
    writes_not_applied: int = 0
    writes_left_unsettled: int = 0
    errors: int = 0


class Reconciler:
    def __init__(
        self,
        *,
        approvals: ApprovalService,
        guard: WriteGuard,
        ledger: OutcomeLedger,
        clock: Clock,
        min_age_ms: int = 120_000,
    ) -> None:
        self.approvals = approvals
        self.guard = guard
        self.ledger = ledger
        self.clock = clock
        self.min_age_ms = min_age_ms

    async def run_once(self) -> ReconcileReport:
        report = ReconcileReport()
        store = self.approvals.approvals
        for check in (store.verify_all, getattr(self.ledger, "verify_all", None)):
            if check is not None:
                report.streams_verified += await asyncio.to_thread(check)
        report.approvals_expired = await self.approvals.sweep_expired()
        records = await asyncio.to_thread(
            lambda: [*store.pending_all(), *store.approved_all()]
        )
        for record in records:
            try:
                if await self.approvals.heal(record):
                    report.approvals_healed += 1
            except Exception as exc:  # one bad record must not stop the rest
                report.errors += 1
                logger.error(f"heal of approval {record.approval_id} failed: {exc}")
        everything = await asyncio.to_thread(self.ledger.unsettled)
        report.writes_seen = len(everything)
        cutoff = self.clock.now_ms() - self.min_age_ms
        old = await asyncio.to_thread(self.ledger.unsettled, cutoff)
        report.writes_too_young = max(0, len(everything) - len(old))
        for item in old:
            try:
                verdict = await self.guard.reconcile(item)
            except Exception as exc:
                report.errors += 1
                logger.error(f"read-back of write {item.call_id} failed: {exc}")
                continue
            if verdict.outcome is WriteOutcome.APPLIED:
                report.writes_applied += 1
            elif verdict.outcome is WriteOutcome.NOT_APPLIED:
                report.writes_not_applied += 1
            else:
                report.writes_left_unsettled += 1
        logger.info(f"adaptive trust reconciliation: {report}")
        return report


__all__ = ["ReconcileReport", "Reconciler"]
