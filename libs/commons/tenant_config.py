import os
from typing import Dict

from libs.data_models.tenant_model import EmailPasswordConfig, SSOProvider, TenantConfig

OIDC_PROVIDER_NAME = os.getenv("OIDC_PROVIDER_NAME")

TENANT_CONFIGS: Dict[str, TenantConfig] = {
    "Acme.com": TenantConfig(
        tenant_id="acme_main",
        domain="Acme.com",
        name="Acme",
        sso_providers=[
            SSOProvider(
                idp="pingone",
                name="PingOne",
                type="OIDC",
                redirect_url="https://harness-demo-gene.Acme.com",
                display_name="Login with acme Email",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
    ),
    "external.gene.com": TenantConfig(
        tenant_id="gene_main",
        domain="external.gene.com",
        name="Gene",
        sso_providers=[
            SSOProvider(
                idp=f"{OIDC_PROVIDER_NAME}",
                name="PingOne",
                type="OIDC",
                redirect_url=f"https://{os.getenv('API_DOMAIN_NAME')}",
                display_name="Login with Roche SSO",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
    ),
    "businesspartner.roche.com": TenantConfig(
        tenant_id="roche_main",
        domain="businesspartner.roche.com",
        name="Roche",
        sso_providers=[
            SSOProvider(
                idp=f"{OIDC_PROVIDER_NAME}",
                name="PingOne",
                type="OIDC",
                redirect_url=f"https://{os.getenv('API_DOMAIN_NAME')}",
                display_name="Login with Roche SSO",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
    ),
    "gene.com": TenantConfig(
        tenant_id="gene_main",
        domain="gene.com",
        name="Gene",
        sso_providers=[
            SSOProvider(
                idp=f"{OIDC_PROVIDER_NAME}",
                name="PingOne",
                type="OIDC",
                redirect_url=f"https://{os.getenv('API_DOMAIN_NAME')}",
                display_name="Login with Gene SSO",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
    ),
    "amanAcme.onmicrosoft.com": TenantConfig(
        tenant_id="amanacme",
        domain="amanAcme.onmicrosoft.com",
        name="Aman acme",
        sso_providers=[
            SSOProvider(
                idp="",
                name="",
                type="",
                redirect_url="",
                display_name="Login with acme MS",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
        auth_broker="aad",
    ),
    "its.clienta.com": TenantConfig(
        tenant_id="clienta",
        domain="its.clienta.com",
        name="Johnson & Johnson",
        sso_providers=[
            SSOProvider(
                idp="",
                name="",
                type="",
                redirect_url="",
                display_name="Login with CLIENTA SSO",
                enabled=True,
            )
        ],
        email_password_config=EmailPasswordConfig(
            enabled=False,
            allow_signup=False,
            require_email_verification=True,
            min_password_length=8,
            require_uppercase=True,
            require_lowercase=True,
            require_digits=True,
            require_symbols=True,
        ),
        enabled=True,
        auth_broker="aad",
    ),
}
