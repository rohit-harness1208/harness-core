"""GetFormDefinition use-case — serve the persona's server-driven form.

Orchestration only: ask the FormDefinitionPort for the (persona, variant) form
with prefill values, return the wire envelope. See FORM_SCHEMA.md.

Copied from ``integrations/v2/application/get_form_definition.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from control_plane.features.call_logging.domain.ports.form_provider import (
    FormDefinitionPort,
)


class GetFormDefinition:
    def __init__(self, form_provider: FormDefinitionPort):
        self._forms = form_provider

    def execute(self, persona: str, variant: str, values: dict | None = None) -> dict:
        definition = self._forms.get_form(persona, variant, values or {})
        return definition.to_dict()
