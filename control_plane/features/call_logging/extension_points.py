"""What a client pack plugs into call logging (exported through sdk).

``CrmV2Pack``: the client's Crm CRM v2 code. Core used to load it by module
path (``libs.tenant_configs.<tenant>.crm_v2[.reads|.prefill|...]``) and read
functions and constants off each module, some of them optional (absent ->
``getattr`` default). The pack hands out the same namespaces, one accessor per
old module, so core reads the same names with the same fallbacks; each accessor
is called where core used to import the module, so a client without that code
fails at the same point and with the same error as before.

Core asks the deployment's (or the named tenant's) pack for it through
``client_extensions(tenant).get(CrmV2Pack)``.
"""

from abc import ABC, abstractmethod
from typing import Any


class CrmV2Pack(ABC):
    """A client's Crm CRM v2 code, one namespace per old module."""

    @abstractmethod
    def providers(self) -> list[Any]:
        """The client's Crm v2 providers to attach to the provider registry
        (its old ``get_crm_providers()``); empty when the client has none."""

    @abstractmethod
    def hooks(self) -> Any:
        """Form and write hooks (the old ``crm_v2`` package): e.g.
        ``get_form_definition``, ``enrich_request``, ``build_write_payload``,
        ``validate_request``, ``draft_mode``; core reads each with ``getattr``."""

    @abstractmethod
    def reads(self) -> Any:
        """SOQL builders and parsers (the old ``crm_v2.reads``)."""

    @abstractmethod
    def planned_call_reads(self) -> Any:
        """Planned-call and calendar reads (the old ``crm_v2.reads_planned_calls``)."""

    @abstractmethod
    def prefill(self) -> Any:
        """Prefill mappers (the old ``crm_v2.prefill``): ``resolve_mapper``."""

    @abstractmethod
    def hydrate(self) -> Any:
        """Form hydration (the old ``crm_v2.hydrate``)."""

    @abstractmethod
    def calendar(self) -> Any:
        """Calendar styling (the old ``crm_v2.calendar``): ``decorate``."""

    @abstractmethod
    def terminology(self) -> Any:
        """Brand terminology (the old ``terminology``): ``expand_combo_brand``."""

    @abstractmethod
    def account_levels(self) -> Any:
        """Account (OPAL) levels and the personas that see them (the old
        ``crm_v2.account_levels``)."""

    @abstractmethod
    def rep_option_subtitle(self) -> str:
        """The subtitle on a rep (colleague) option in the combined attendee
        search (``attendee_search``). Core used to hard-code one client's text
        for every client."""
