"""TenantSettingsConfig — CrmConfigPort over the existing tenant_settings config.

Reuses v1's ``get_crm_configuration`` (read-only) and packages it as a
``ConnectionConfig`` (api_version + opaque credentials). The fetch fn is
injectable for tests; the default lazy-imports the v1 helper.

Copied from ``integrations/v2/adapters/config/tenant_settings_config.py``.
Changes: ``DEFAULT_API_VERSION`` comes from
``connectors.crm.crm.credentials`` (a recorded copy, same value); tenant
settings and the v1 Crm config are still read through ``libs`` (no copy with
the same call).
"""

from typing import Callable

from control_plane.connectors.crm.crm.credentials import DEFAULT_API_VERSION
from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.models.write_transport import (
    WriteTransport,
)
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort

# tenant_settings key holding the WRITE transport (envelope/url/auth). Absent → the
# read connection's Salesforce composite over OAuth (see get_write_transport).
WRITE_TRANSPORT_KEY = "crm_crm_write_integration"

# tenant_settings key holding the CRM record deep-link (base URL or a {id} template).
RECORD_URL_KEY = "crm_crm_record_url"


class TenantSettingsConfig(CrmConfigPort):
    def __init__(self, fetch: Callable[[str], dict] | None = None):
        self._fetch = fetch

    def get_connection(self, tenant: str) -> ConnectionConfig:
        config = self._fetcher()(tenant) or {}
        api_version = config.get("apiVersion") or DEFAULT_API_VERSION
        return ConnectionConfig(api_version=api_version, credentials=config)

    def get_write_transport(self, tenant: str) -> WriteTransport:
        from libs.database.tenant_settings_repository import get_tenant_setting_by_key

        raw = get_tenant_setting_by_key(tenant, WRITE_TRANSPORT_KEY) or {}
        if not raw:
            return WriteTransport()  # default: SF composite over the read connection
        return WriteTransport(
            envelope=raw.get("envelope") or "composite",
            auth=raw.get("auth") or {"mechanism": "oauth"},
            url=raw.get("url"),
            checksum=raw.get("checksum"),
        )

    def get_record_url_template(self, tenant: str) -> str | None:
        """The tenant's CRM record deep-link, stored under ``crm_crm_record_url`` as
        either a plain string or ``{"url": ...}`` — a base URL or a ``{id}`` template.
        None if not configured (the FE then simply shows no link)."""
        from libs.database.tenant_settings_repository import get_tenant_setting_by_key

        raw = get_tenant_setting_by_key(tenant, RECORD_URL_KEY)
        if not raw:
            return None
        if isinstance(raw, str):
            return raw or None
        if isinstance(raw, dict):
            value = raw.get("url") or raw.get("template") or raw.get("base")
            return value or None
        return None

    def _fetcher(self) -> Callable[[str], dict]:
        if self._fetch is not None:
            return self._fetch
        from control_plane.connectors.crm.crm.v1.crm_config import (
            get_crm_configuration,
        )

        return get_crm_configuration
