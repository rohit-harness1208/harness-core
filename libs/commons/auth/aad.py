import base64
import json as _json
import os
import time
import uuid
from typing import Any, Optional

import dotenv

from libs.logging.logging import get_logger

from .aad_token_audit import record_aad_token_exchange
from .cognito import Tokens, User
from .http_client import get_http_client

dotenv.load_dotenv()
logger = get_logger(__name__)

GRAPH_SCOPE = "User.Read.All Group.Read.All offline_access"


class AADAuth:
    """Microsoft Entra ID (Azure AD) OAuth2/OIDC client.

    Mirrors the CognitoAuth interface so the rest of the codebase can treat
    Cognito and AAD interchangeably at the token-exchange / user-info layer.
    """

    def __init__(self):
        self.tenant_id = os.getenv("AAD_TENANT_ID")
        self.client_id = os.getenv("AAD_CLIENT_ID")
        self.client_secret = os.getenv("AAD_CLIENT_SECRET")

        base = f"https://login.microsoftonline.com/{self.tenant_id}/oauth2/v2.0"
        self.token_url = f"{base}/token"
        self.authorize_url = f"{base}/authorize"
        self.jwks_url = (
            f"https://login.microsoftonline.com/{self.tenant_id}/discovery/v2.0/keys"
        )
        self.graph_me_url = "https://graph.microsoft.com/v1.0/me"
        self.graph_check_member_groups_url = (
            "https://graph.microsoft.com/v1.0/users/{oid}/checkMemberGroups"
        )
        self.issuer = f"https://login.microsoftonline.com/{self.tenant_id}/v2.0"

    async def _post_token(
        self,
        data: dict[str, str],
        error_prefix: str,
        *,
        default_refresh_token: str = "",
        audit_context: Optional[dict[str, Any]] = None,
    ) -> Tokens:
        """POST to the AAD token endpoint; audit the attempt either way.

        The audit row (TEMPORARY, see aad_token_audit) never affects the
        outcome: it is written in the background and cannot raise.
        """
        resp = None
        # Sent to and echoed by AAD, so every row -- success included -- has
        # an id Microsoft support can look up.
        client_request_id = str(uuid.uuid4())
        audit = {
            "flow": data["grant_type"],
            "started": time.monotonic(),
            "context": {
                "aad_tenant_id": self.tenant_id,
                "client_id": self.client_id,
                "client_request_id": client_request_id,
                **(audit_context or {}),
            },
        }
        try:
            resp = await get_http_client().post(
                self.token_url,
                data=data,
                headers={
                    "client-request-id": client_request_id,
                    "return-client-request-id": "true",
                },
            )
            if resp.status_code != 200:
                logger.error(f"{error_prefix}: {resp.text}")
                raise Exception(f"{error_prefix}: {resp.text}")

            body = resp.json()
            tokens = Tokens(
                access_token=body["access_token"],
                id_token=body.get("id_token", ""),
                refresh_token=body.get("refresh_token", default_refresh_token),
                expires_in=body.get("expires_in", 3600),
            )
        except Exception as exc:
            record_aad_token_exchange(response=resp, exc=exc, **audit)
            raise
        record_aad_token_exchange(response=resp, id_token=tokens.id_token, **audit)
        return tokens

    async def exchange_code(
        self,
        code: str,
        redirect_uri: str,
        *,
        user_agent: Optional[str] = None,
        client_ip: Optional[str] = None,
    ) -> Tokens:
        """Exchange an authorization code for tokens."""
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "scope": GRAPH_SCOPE,
        }
        return await self._post_token(
            data,
            "AAD token exchange failed",
            audit_context={
                "redirect_uri": redirect_uri,
                "user_agent": user_agent,
                "client_ip": client_ip,
            },
        )

    async def get_user(self, access_token: str) -> tuple[User, str]:
        """Build a User from the AAD access-token claims + Graph /me."""
        import json as _json

        payload = access_token.split(".")[1]
        payload += "=" * (4 - len(payload) % 4)
        claims = _json.loads(base64.urlsafe_b64decode(payload))

        oid = claims.get("oid", "")
        email = claims.get("preferred_username") or claims.get("upn", "")

        graph_email = None
        try:
            headers = {"Authorization": f"Bearer {access_token}"}
            client = get_http_client()
            resp = await client.get(self.graph_me_url, headers=headers)
            if resp.status_code == 200:
                me = resp.json()
                graph_email = me.get("mail") or me.get("userPrincipalName")
        except Exception as exc:
            logger.warning(
                f"Graph /me call failed, falling back to token claims: {exc}"
            )

        user = User(
            sub=claims.get("sub", ""),
            email=graph_email or email,
            email_verified=True,
            groups=None,
            provider_user_id=self.normalize_username(claims.get("unique_name", "")),
            role=None,
            tenant_id=None,
            app_access_status=None,
        )
        return user, oid

    def normalize_username(self, email: str) -> str:
        if not email:
            return email

        email = email.lower()
        domain = "@its.clienta.com"

        if email.endswith(domain):
            return email[: -len(domain)]

        return email

    async def get_group_display_names(
        self, access_token: str, group_ids: list[str]
    ) -> dict[str, str]:
        """Fetch display names for a list of group IDs via Graph API.

        Returns {group_id: display_name}. Missing/errored groups are omitted.
        Uses a $batch request to fetch all in one call.
        """
        if not group_ids:
            return {}

        batch_requests = [
            {
                "id": gid,
                "method": "GET",
                "url": f"/groups/{gid}?$select=id,displayName",
            }
            for gid in group_ids
        ]
        client = get_http_client()
        resp = await client.post(
            "https://graph.microsoft.com/v1.0/$batch",
            headers={"Authorization": f"Bearer {access_token}"},
            json={"requests": batch_requests},
        )
        if resp.status_code != 200:
            logger.warning(
                f"Graph $batch failed ({resp.status_code}): {resp.text[:300]}"
            )
            return {}

        result = {}
        for item in resp.json().get("responses", []):
            if item.get("status") == 200:
                body = item.get("body", {})
                result[body["id"]] = body["displayName"]
            else:
                logger.warning(
                    f"Graph $batch: group {item.get('id')} returned status {item.get('status')}"
                )
        return result

    async def check_member_groups(
        self, access_token: str, user_oid: str, group_ids: list[str]
    ) -> list[str]:
        """Call Graph checkMemberGroups with multiple group IDs.

        Returns the subset of group_ids that the user is a member of.
        """
        url = self.graph_check_member_groups_url.format(oid=user_oid)
        client = get_http_client()
        resp = await client.post(
            url,
            headers={"Authorization": f"Bearer {access_token}"},
            json={"groupIds": group_ids},
        )
        if resp.status_code != 200:
            logger.error(
                f"checkMemberGroups failed ({resp.status_code}): {resp.text[:500]}"
            )
            return []
        return resp.json().get("value", [])

    async def is_member_of_group(
        self, access_token: str, user_oid: str, group_id: str
    ) -> bool:
        matched = await self.check_member_groups(access_token, user_oid, [group_id])
        return group_id in matched

    async def refresh_tokens(self, refresh_token: str) -> Tokens:
        """Refresh tokens using an AAD refresh token."""
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
            "scope": GRAPH_SCOPE,
        }

        return await self._post_token(
            data, "AAD token refresh failed", default_refresh_token=refresh_token
        )

    async def exchange_ropc(self, username: str, password: str) -> Tokens:
        """Resource Owner Password Credentials grant -- for integration tests only."""
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "username": username,
            "password": password,
            "grant_type": "password",
            "scope": GRAPH_SCOPE,
        }

        return await self._post_token(
            data,
            "AAD ROPC exchange failed",
            audit_context={"upn": username},
        )


aad_auth = AADAuth()


async def resolve_role_from_groups(
    access_token: str, oid: str, tenant_name: str
) -> tuple[Optional[str], bool]:
    """Resolve the highest-priority role for a user based on AD group membership.

    Reads aad_config from the tenant_settings DB table (setting_key='aad_config').
    Falls back to AAD_GROUP_ROLE_MAP / AAD_ROLE_PRIORITY env vars if not found in DB.

    Returns (resolved_role, group_gating_active) where:
      - resolved_role: matched role name, or None if user is not in any mapped group
      - group_gating_active: True when group gating is configured (even if no match)
    """
    from libs.database.tenant_settings_repository import get_aad_config_by_tenant_name

    aad_config = get_aad_config_by_tenant_name(tenant_name) if tenant_name else None

    if aad_config:
        group_role_map: dict[str, str] = aad_config.get("group_role_map") or {}
        role_priority: list[str] = aad_config.get("role_priority") or []
    else:
        # Fall back to env vars
        group_role_map_raw = os.getenv("AAD_GROUP_ROLE_MAP", "")
        if not group_role_map_raw or group_role_map_raw.strip() in ("", "{}"):
            return None, False
        try:
            group_role_map = _json.loads(group_role_map_raw)
        except _json.JSONDecodeError:
            logger.error(f"AAD_GROUP_ROLE_MAP is not valid JSON: {group_role_map_raw}")
            return None, False
        role_priority_raw = os.getenv("AAD_ROLE_PRIORITY", "")
        role_priority = [r.strip() for r in role_priority_raw.split(",") if r.strip()]

    if not group_role_map:
        return None, False

    all_group_ids = list(group_role_map.keys())
    matched_group_ids = await aad_auth.check_member_groups(
        access_token, oid, all_group_ids
    )

    matched_roles = [
        group_role_map[gid] for gid in matched_group_ids if gid in group_role_map
    ]
    if not matched_roles:
        return None, True

    for role in role_priority:
        if role in matched_roles:
            return role, True

    return matched_roles[0], True
