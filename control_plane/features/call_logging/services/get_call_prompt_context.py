"""GetCallPromptContext — read a single Call2's who/where/when to prime the
post-call voice assistant's system prompt for a call the rep started from the
calendar's "Start Call" button. Orchestration only; the SOQL + parser are
tenant-owned (see the tenant's ``reads.call_prompt_context_soql``/
``parse_call_prompt_context``).

Copied from ``integrations/v2/application/get_call_prompt_context.py``.
Changes: imports point at this feature's copies (and connectors' recorded
copies); nothing else changed.
"""

from typing import Callable

from libs.logging.logging import get_logger

from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort
from control_plane.features.call_logging.domain.ports.crm_reads import CrmReadsPort

logger = get_logger(__name__)


class GetCallPromptContext:
    def __init__(
        self,
        config: CrmConfigPort,
        client_factory: Callable[[ConnectionConfig], CrmClientPort],
        reads_factory: Callable[[str, CrmClientPort], CrmReadsPort],
    ):
        self._config = config
        self._client_factory = client_factory
        self._reads_factory = reads_factory

    async def execute(self, tenant: str, call_id: str) -> dict | None:
        """Best-effort: a read failure (bad id, CRM outage) returns None rather
        than blocking the call from starting."""
        if not call_id:
            return None
        try:
            connection = self._config.get_connection(tenant)
            client = self._client_factory(connection)
            reads = self._reads_factory(tenant, client)
            return await reads.call_prompt_context(call_id)
        except Exception as exc:
            logger.warning(
                "[get_call_prompt_context] read failed for %s/%s: %s",
                tenant,
                call_id,
                exc,
            )
            return None
