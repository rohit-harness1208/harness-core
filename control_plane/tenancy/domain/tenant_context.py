"""Which client this process serves, and how tenant names are normalised.

One process serves one client. Its ``TenantContext`` is built once from
settings (see ``services.tenant_context``) and carries the canonical tenant
name, the environment and the client's config.

``name`` picks the client's pack, config, prompts and secrets. ``data_tenant``
says whose data rows the process reads and writes; it is ``name`` unless the
client's config sets ``data_tenant`` (a client that reads another
tenant's data).
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from control_plane.tenancy.domain.client_config import ClientConfig


class TenantMismatch(ValueError):
    """A request names a different tenant than the one this process serves."""


def canonical_tenant_name(value: str | None, aliases: Mapping[str, str]) -> str:
    """``value`` stripped and lowercased, with an alias replaced by its tenant.

    A name that is not an alias comes back normalised but otherwise unchanged,
    and an empty value gives ``""``.
    """
    normalized = str(value or "").strip().lower()
    return aliases.get(normalized, normalized)


class TenantContext(BaseModel):
    """The deployment's tenant: canonical name, environment and client config."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    environment: str
    config: ClientConfig

    @property
    def data_tenant(self) -> str:
        """Whose data rows this process reads and writes."""
        return self.config.data_tenant

    def canonical(self, value: str | None) -> str:
        """``value`` normalised with this client's aliases."""
        return canonical_tenant_name(value, self.config.alias_map())

    def is_same_tenant(self, value: str | None) -> bool:
        """Whether ``value`` (a name or alias, any case) names this tenant."""
        return self.canonical(value) == self.name

    def is_data_tenant(self, value: str | None) -> bool:
        """Whether ``value`` (a name or alias, any case) names the data tenant."""
        return self.canonical(value) == self.data_tenant
