"""CRM connector base class and vendor plugs."""

from control_plane.connectors.crm.base import (
    CompositeResult,
    CrmConnector,
    Picklist,
    PicklistValue,
)

__all__ = ["CompositeResult", "CrmConnector", "Picklist", "PicklistValue"]
