"""
Abstract interface for loading config by identifier.
Replaces direct load of JSON config files; implementations provide the config dict.

Copied from ``libs/tenant_contract/config.py`` as a client-pack extension point
(socket): core asks the deployment's (or the named tenant's) pack for it through
``client_extensions(tenant).get(...)``. Changes: the class name; methods
unchanged.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class TenantConfigSource(ABC):
    """Provides config dict for a given identifier. Used by prompts, VAPI config, workflow."""

    @abstractmethod
    def get_tenant_config(self, tenant_id: str) -> Dict[str, Any]:
        """Return config dict (e.g. from JSON). Keys and structure are implementation-defined."""
        ...

    def crm_v1_requires_hcp_site_corp(self) -> bool:
        """Whether the v1 CRM readiness gate demands a captured HCP.

        The v1 gate refuses to open a post-call CRM draft unless the session
        carries an HCP with both ``hcp_site_id`` and ``hcp_corp_id``.

        Default ``True`` — the historical, strict behavior. Tenants whose reps
        pick the HCP/HCO manually in the CRM form override this to ``False``;
        for them the account requirement is enforced at the Crm write layer
        instead. CRM v2 has its own readiness flow and ignores this flag.
        """
        return True

    def get_mobile_deep_link(self, session_id: str, tokens: Any, user: Any) -> str:
        """Build the mobile OAuth redirect URL.

        Default: custom URL-scheme deep link (``acmeharness://auth-success#…``).
        Tenants that use a web-based universal link should override this method.
        """
        from urllib.parse import quote

        base = "acmeharness://auth-success"
        return (
            f"{base}#"
            f"access_token={quote(tokens.access_token)}&"
            f"refresh_token={quote(tokens.refresh_token)}&"
            f"expires_in={tokens.expires_in}&"
            f"user_id={quote(user.id or user.sub)}&"
            f"email={quote(user.email)}&"
            f"harness_session={session_id}"
        )
