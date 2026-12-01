"""CrmConfigPort — tenant connection config seam (credentials + api_version).

Copied from ``integrations/v2/domain/ports/crm_config.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod

from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.models.write_transport import (
    WriteTransport,
)


class CrmConfigPort(ABC):
    @abstractmethod
    def get_connection(self, tenant: str) -> ConnectionConfig:
        """Return the tenant's CRM connection config (api_version + credentials)."""

    def get_write_transport(self, tenant: str) -> WriteTransport:
        """The tenant's WRITE transport (envelope + url + auth). Default: Salesforce
        composite over the read connection (OAuth)."""
        return WriteTransport()

    def get_record_url_template(self, tenant: str) -> str | None:
        """The tenant's CRM record deep-link base or ``{id}`` template (for showing a
        "View in CRM" link). None if not configured."""
        return None
