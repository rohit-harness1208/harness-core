"""ConnectionConfig — CRM connection settings the product layer passes around.

SRP: carry the tenant's API version + an **opaque** credentials payload. The
product layer treats `credentials` as a black box; only the CRM adapter (Crm)
interprets it. `api_version` is the single source used for both the client and
the composite build.

Copied from ``integrations/v2/domain/models/connection.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConnectionConfig:
    api_version: str
    credentials: dict  # opaque to the product layer; interpreted by the CRM adapter
