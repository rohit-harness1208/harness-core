"""BuildRecordLink — a call's "View in CRM" deep-link from tenant config.

Single resolver used by both the form load (show a link for an existing call) and
the submit response (link to what was just saved/submitted). The link base/template
lives in tenant_settings (``get_record_url_template``); the URL shape is built by the
injected builder. Returns None when unconfigured or no record id — the FE just omits
the link.

Copied from ``integrations/v2/application/build_record_link.py``. Changes:
``build_record_url`` comes from ``connectors.crm.crm.links`` (a recorded
copy).
"""

from typing import Callable

from control_plane.connectors.crm.crm.links import build_record_url
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort


class BuildRecordLink:
    def __init__(
        self,
        config: CrmConfigPort,
        url_builder: Callable[[str, str], str | None] = build_record_url,
    ):
        self._config = config
        self._build = url_builder  # (template_or_base, record_id) -> url | None
        # Per-tenant template cache: a fresh BuildRecordLink is wired up per request
        # (see composition/factory.py), but within that one request `execute` can be
        # called once per record (e.g. once per calendar event) — without this, that
        # was a DB round-trip per event for a value that never changes mid-request.
        self._template_cache: dict[str, str | None] = {}

    def execute(self, tenant: str, record_id: str | None) -> str | None:
        if not record_id:
            return None
        template = self._get_template(tenant)
        if not template:
            return None
        try:
            return self._build(template, record_id)
        except Exception:
            return None

    def _get_template(self, tenant: str) -> str | None:
        if tenant not in self._template_cache:
            try:
                self._template_cache[tenant] = self._config.get_record_url_template(
                    tenant
                )
            except Exception:
                self._template_cache[tenant] = None
        return self._template_cache[tenant]
