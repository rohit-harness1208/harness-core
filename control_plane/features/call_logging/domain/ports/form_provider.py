"""FormDefinitionPort — persona-owned server-driven form definition seam.

Copied from ``integrations/v2/domain/ports/form_provider.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod

from control_plane.features.call_logging.domain.forms import FormDefinition


class FormDefinitionPort(ABC):
    @abstractmethod
    def get_form(self, persona: str, variant: str, values: dict) -> FormDefinition:
        """Build the form definition for a (persona, variant), with prefill values.

        ``variant`` selects a persona's form shape; OS ships a single "default"
        form that handles every call type dynamically. Implemented by the tenant
        adapter over the persona-owned definition (``personas/<p>_form.py``).
        """
