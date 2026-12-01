"""CrmClientAdapter — CrmClientPort over the crm_v2 SDK transport.

Builds a `CrmClientV2` from the connection config and drives submits through
the SDK `CompositeRunner`. The client is injectable for tests.

Copied from ``integrations/v2/adapters/crm/client_adapter.py``. Changes:
imports point at this feature's copies; the Crm v2 client, accessors and
composite runner are the connector's as-is copies (``connectors.crm.crm``
``client_v2``, ``accessors``, ``composite_runner``), not its reshaped
``CrmClient``/``CrmCrmConnector``.
"""

from control_plane.connectors.crm.crm import accessors
from control_plane.connectors.crm.crm.client_v2 import CrmClientV2
from control_plane.connectors.crm.crm.composite_runner import CompositeRunner
from control_plane.connectors.crm.crm.credentials import CrmCredentials
from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort


class CrmClientAdapter(CrmClientPort):
    def __init__(self, connection: ConnectionConfig, client=None):
        if client is None:
            credentials = CrmCredentials.from_tenant_config(
                connection.credentials, connection.api_version
            )
            client = CrmClientV2(credentials)
        self._client = client
        self._runner = CompositeRunner(client)

    async def submit_composite(self, composite: dict) -> dict:
        return await self._runner.submit(composite)

    async def query(self, soql: str) -> list[dict]:
        return await accessors.query_records(self._client, soql)

    async def picklist_values(
        self, object_type: str, record_type_id: str, field: str
    ) -> dict:
        return await self._client.picklist_values(object_type, record_type_id, field)

    async def get_record(self, object_type: str, record_id: str) -> dict:
        return await self._client.get_record(object_type, record_id)
