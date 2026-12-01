"""CrmNotifier port + NullNotifier + ``safe_notify`` call-site guard.

Copied from ``libs/crm_notifier/base.py``. Changes: imports point at this
feature's copies (and connectors' recorded copies); nothing else changed.
"""

import asyncio
from abc import ABC, abstractmethod

from libs.logging.logging import get_logger

from control_plane.features.call_logging.services.crm_notifier.event import CrmEvent

logger = get_logger(__name__)

# Default per-notification budget. Every notification is awaited inline on the
# CRM submit path, so this is the most one notification can add to a submit.
DEFAULT_TIMEOUT_S = 2.0
# ``safe_notify``'s hard cap: a little more than the notifier's own budget, so a
# well-behaved notifier times out (and reports) itself before being cancelled.
GUARD_TIMEOUT_S = DEFAULT_TIMEOUT_S + 0.5


class CrmNotifier(ABC):
    @abstractmethod
    async def notify(self, event: CrmEvent) -> None:
        """Deliver ``event``. MUST NOT raise and MUST return within the
        implementation's own timeout — implementations swallow and log every
        failure, so a notification can never change a CRM submit's outcome."""


class NullNotifier(CrmNotifier):
    """No destination configured — drop every event silently."""

    async def notify(self, event: CrmEvent) -> None:
        return None


async def safe_notify(
    notifier: CrmNotifier | None,
    event: CrmEvent,
    *,
    timeout_s: float | None = None,
) -> None:
    """Call-site guard: enforce the never-raises / bounded-time contract even for a
    misbehaving notifier. Swallows everything except cancellation of the caller."""
    if notifier is None:
        return
    try:
        await asyncio.wait_for(
            notifier.notify(event),
            timeout=GUARD_TIMEOUT_S if timeout_s is None else timeout_s,
        )
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error(
            "[crm_notifier] notifier %s failed for %s (dropped): %r",
            type(notifier).__name__,
            event.kind,
            e,
        )
