"""TenantFormProvider — implements FormDefinitionPort via tenant convention.

The form definition is **tenant-owned** (`tenant_configs/<tenant>/crm_v2`
exposes `get_form_definition(persona, variant, values)`, symmetric with
`get_crm_providers`). This adapter is the product-layer seam that resolves the
tenant and calls that hook — the use-cases stay tenant-agnostic behind the port.

Copied from ``integrations/v2/adapters/forms/tenant_form_provider.py``.
Changes: imports point at this feature's copies (and connectors' recorded
copies); nothing else changed.
"""

from control_plane.features.call_logging.domain.forms import FormDefinition
from control_plane.features.call_logging.domain.ports.form_provider import (
    FormDefinitionPort,
)
from control_plane.features.call_logging.services.crm_v2_pack import crm_v2_pack

_HOOK = "get_form_definition"


class TenantFormProvider(FormDefinitionPort):
    def __init__(self, tenant: str):
        self._tenant = (tenant or "").strip().lower()

    def get_form(self, persona: str, variant: str, values: dict) -> FormDefinition:
        module = crm_v2_pack(self._tenant).hooks()
        hook = getattr(module, _HOOK, None)
        if hook is None:
            raise LookupError(f"Tenant {self._tenant!r} exposes no {_HOOK}() form hook")
        return hook(persona, variant, values)
