"""The shapes of the sign-in options a user sees after typing their email.

Copied from ``libs.data_models.tenant_model`` (``SSOProvider``,
``TenantDetailsResponse``), as returned by ``/tenant/details`` (built in
``tenant.services.tenant_service.get_tenant_details_by_email``). Shapes only;
building them is ``services/login.py``. The email/password options reuse the
client config's model, which has the same fields and defaults.

``InternalLoginDomains`` is the shape of ``internal_login_domains.yaml``: the
vendor's own sign-in domains, written like a client's ``login`` section, plus
which identity connector each one signs in with.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, model_validator

from control_plane.connectors import registry
from control_plane.connectors.registry import UnknownConnector
from control_plane.tenancy.domain.client_config import EmailPasswordConfig, Login


class SsoOption(BaseModel):
    """One single-sign-on button, with the URL it opens."""

    idp: str
    name: str
    type: str  # "PingOne", "Okta", "SAML", etc.
    redirect_url: str
    display_name: str  # User-friendly name like "Login with Company SSO"
    enabled: bool = True


class LoginOptions(BaseModel):
    """Response model for get_tenant_details API"""

    tenant_id: str
    domain: str
    name: str
    sso_providers: list[SsoOption]
    email_password_config: EmailPasswordConfig
    default_sso_provider: SsoOption | None = None


class InternalLoginDomains(BaseModel):
    """``internal_login_domains.yaml``: login domains and their identity connector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    login: Login
    # Login domain -> identity connector name (as in a client's connectors).
    identity: dict[str, str]

    @model_validator(mode="after")
    def _every_domain_has_a_known_identity(self) -> InternalLoginDomains:
        domains = {d.domain for d in self.login.domains}
        if set(self.identity) != domains:
            raise ValueError(
                "identity must name exactly the login domains: "
                f"{', '.join(sorted(domains ^ set(self.identity)))}"
            )
        for name in self.identity.values():
            try:
                registry.identity(name)
            except UnknownConnector as exc:
                raise ValueError(str(exc)) from None
        return self
