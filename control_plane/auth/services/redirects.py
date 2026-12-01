"""Where sign-in sends the browser, and the cookies it sets.

Copied from ``libs.utils.get_auth_callback`` (the OAuth callback URL),
``authentication.routes.auth`` (``callback``: mobile detection, the web URL,
the session cookie; ``logout``: the cookies cleared) and the tenant config
providers' ``get_mobile_deep_link`` (``libs.tenant_contract.config``, the
custom-scheme default, and the universal-link override in the client
providers). Which deep link a deployment uses is its client config's
``mobile_deep_link``; a deployment without a client config falls back to the
custom scheme, as a tenant without a config provider did.

Values the old code read from the environment come from settings. The old
callback-URL mapping was read once at import; settings are read once per
process too.

As before (bugs kept):

- the ``state`` the login started with is trusted as the web redirect: the
  application URL built from the deployment is used only when ``state`` is
  empty (the route defaults it to ``"/"``), else the redirect is the state's
  ``redirect_url``, unchecked (open redirect);
- ``is_mobile`` in the state counts when truthy, whatever its type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import parse_qs, quote, unquote, urlparse

from control_plane.auth.domain import cookies
from control_plane.auth.domain.session import Session
from control_plane.auth.domain.user import Tokens, User
from control_plane.config import get_settings
from control_plane.tenancy.services.client_config import load_client_config

CUSTOM_SCHEME = "custom_scheme"
UNIVERSAL_LINK = "universal_link"


def callback_url_for_request(
    request_url: str | None, mapping: str | None, default: str
) -> str:
    """Get the appropriate callback URL based on request URL domain

    ``mapping`` is ``"domain1|url1,domain2|url2"``; ``default`` is used when
    nothing matches.
    """
    if not mapping:
        return default

    try:
        # Extract domain from request_url
        domain = None
        if request_url:
            parsed_url = urlparse(request_url)
            if parsed_url.netloc:
                # Parse the mapping: "domain1|url1,domain2|url2"
                url_mappings = {}
                for entry in mapping.split(","):
                    if "|" in entry:
                        mapped_domain, callback_url = entry.strip().split("|", 1)
                        url_mappings[mapped_domain.strip()] = callback_url.strip()

                # First, try exact netloc match (includes port, e.g., localhost:5173)
                if parsed_url.netloc in url_mappings:
                    return url_mappings[parsed_url.netloc]

                # Fallback to primary domain matching
                domain_parts = parsed_url.netloc.split(".")
                if len(domain_parts) >= 2:
                    domain = ".".join(domain_parts[-2:])
                    if domain in url_mappings:
                        return url_mappings[domain]

    except (ValueError, Exception):
        pass

    # Fallback to default callback URL
    return default


def callback_url(request_url: str | None) -> str:
    """The OAuth callback URL for a sign-in started from ``request_url``."""
    auth = get_settings().auth
    return callback_url_for_request(
        request_url, auth.callback_urls_mapping, auth.callback_url
    )


def is_mobile_state(state: str) -> bool:
    """Whether the callback ``state`` says the sign-in came from the mobile app.

    ``is_mobile`` in the state object, else ``is_mobile=true`` in its
    ``redirect_url`` query. A state that is not JSON is not mobile.
    """
    is_request_from_mobile = False
    try:
        # First check if state contains mobile information
        state_obj = json.loads(unquote(state))
        if isinstance(state_obj, dict):
            # Check if is_mobile is directly in the state object
            is_request_from_mobile = state_obj.get("is_mobile", False)

            # Also check redirect_url query parameters as fallback
            if not is_request_from_mobile:
                redirect_url = state_obj.get("redirect_url", "")

                parsed = urlparse(redirect_url)
                query_params = parse_qs(parsed.query)
                is_request_from_mobile = (
                    query_params.get("is_mobile", ["false"])[0].lower() == "true"
                )
    except (json.JSONDecodeError, TypeError, KeyError):
        # Fallback to user agent detection
        is_request_from_mobile = False
    return is_request_from_mobile


def custom_scheme_deep_link(session_id: str, tokens: Tokens, user: User) -> str:
    """Custom URL-scheme deep link (``acmeharness://auth-success#…``)."""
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


def universal_link_deep_link(session_id: str, app_domain: str) -> str:
    """Web-based universal link with session ID in the path."""
    return f"{app_domain}/auth-success/{session_id}"


def mobile_deep_link(
    kind: str, session_id: str, tokens: Tokens, user: User, app_domain: str
) -> str:
    """The deep link of ``kind`` (``ClientConfig.mobile_deep_link``)."""
    if kind == UNIVERSAL_LINK:
        return universal_link_deep_link(session_id, app_domain)
    return custom_scheme_deep_link(session_id, tokens, user)


def application_url(
    state: str,
    request_url: str,
    *,
    environment: str | None,
    tenant: str | None,
    root_domain: str | None,
    product_code: str | None,
) -> str:
    """Where the web app is sent after sign-in: ``request_url`` unless ``state`` is empty."""
    application_config = {
        "environment": environment,
        "tenant": tenant,
        "root_domain": root_domain,
        "product_code": product_code,
        "url_scheme": ("http" if environment == "local" else "https"),
    }

    if application_config.get("environment") != "prod":
        application_url = (
            f"{application_config.get('url_scheme')}://app.{application_config.get('environment')}.{application_config.get('tenant')}.{application_config.get('product_code')}.{application_config.get('root_domain')}"
            "/"
        )
    else:
        application_url = (
            f"{application_config.get('url_scheme')}://app.{application_config.get('tenant')}.{application_config.get('product_code')}.{application_config.get('root_domain')}"
            "/"
        )

    if application_config.get("environment") == "local":
        application_url = "http://localhost:5173"

    if state:
        application_url = request_url

    return application_url


@dataclass(frozen=True)
class LoginRedirect:
    """Where to send the browser after sign-in, and the cookie to set (if any)."""

    url: str
    # ``set_cookie`` keyword arguments; None for the mobile deep link.
    cookie: dict | None = None


class RedirectService:
    def deep_link_kind(self) -> str:
        """The deployment's client ``mobile_deep_link``.

        A deployment without a client config (or with an unreadable one) gets
        the custom scheme, as before.
        """
        tenant = (get_settings().deployment.tenant_name or "").strip().lower()
        try:
            return load_client_config(tenant).mobile_deep_link
        except Exception:
            return CUSTOM_SCHEME

    def after_login(
        self, state: str, request_url: str, session: Session, tokens: Tokens
    ) -> LoginRedirect:
        """The redirect at the end of ``/auth/callback``.

        Mobile: the deep link, no cookie. Web: the application URL with the
        session cookie (10 days, matching the session TTL).
        """
        settings = get_settings()
        if is_mobile_state(state):
            # Mobile: deep link per client config
            app_domain = settings.deployment.app_domain_name or ""
            try:
                url = mobile_deep_link(
                    self.deep_link_kind(),
                    session.session_id,
                    tokens,
                    session.user,
                    app_domain,
                )
            except Exception:
                # Fallback to default custom URL scheme
                url = custom_scheme_deep_link(session.session_id, tokens, session.user)
            return LoginRedirect(url=url)

        # Web: Use cookie-based session
        deployment = settings.deployment
        url = application_url(
            state,
            request_url,
            environment=deployment.environment,
            tenant=deployment.tenant_name,
            root_domain=deployment.root_domain,
            product_code=deployment.product_code,
        )
        return LoginRedirect(url=url, cookie=cookies.set_cookie(session.session_id))

    def logout_cookies(self) -> list[dict]:
        """``set_cookie`` keyword arguments clearing the session cookie, per domain.

        As before, only the ``ALLOWED_ORIGINS`` root domains are cleared, never
        the host-only cookie.
        """
        domains = cookies.cookie_domains(get_settings().auth.allowed_origins)
        return [cookies.clear_cookie_with_domain(domain) for domain in domains]


__all__ = [
    "CUSTOM_SCHEME",
    "UNIVERSAL_LINK",
    "LoginRedirect",
    "RedirectService",
    "application_url",
    "callback_url",
    "callback_url_for_request",
    "custom_scheme_deep_link",
    "is_mobile_state",
    "mobile_deep_link",
    "universal_link_deep_link",
]
