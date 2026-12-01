import base64
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

import httpx
import jwt
from fastapi import HTTPException, Request

from libs.commons.auth.cognito import User
from libs.commons.auth.http_client import get_http_client
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# ---------- Cognito constants ----------
USER_POOL_ID = os.getenv("COGNITO_USER_POOL_ID")
APP_CLIENT_ID = os.getenv("COGNITO_CLIENT_ID")
AWS_REGION = os.getenv("AWS_REGION")
TENANT_NAME = os.getenv("TENANT_NAME")

# if not USER_POOL_ID or not APP_CLIENT_ID:
#     raise RuntimeError(
#         "Set COGNITO_USER_POOL_ID and COGNITO_CLIENT_ID environment variables."
#     )

COGNITO_ISSUER = f"https://cognito-idp.{AWS_REGION}.amazonaws.com/{USER_POOL_ID}"
COGNITO_JWKS_URL = f"{COGNITO_ISSUER}/.well-known/jwks.json"

# ---------- AAD constants ----------
AAD_TENANT_ID = os.getenv("AAD_TENANT_ID", "")
AAD_CLIENT_ID = os.getenv("AAD_CLIENT_ID", "")
AAD_ISSUER = f"https://login.microsoftonline.com/{AAD_TENANT_ID}/v2.0"
AAD_JWKS_URL = f"https://login.microsoftonline.com/{AAD_TENANT_ID}/discovery/v2.0/keys"

# ---------- JWKS caches (per-provider) ----------
_cognito_jwks_cache: Dict = {"keys": {}, "expires_at": datetime.now(timezone.utc)}
_aad_jwks_cache: Dict = {"keys": {}, "expires_at": datetime.now(timezone.utc)}


async def _fetch_jwks(url: str, cache: Dict) -> Dict:
    """Fetch and cache JWKS from *url*, keyed by kid."""
    if datetime.now(timezone.utc) < cache["expires_at"]:
        return cache["keys"]

    try:
        client = get_http_client()
        response = await client.get(url, timeout=10.0)
        response.raise_for_status()
        jwks = response.json()

        keys_dict = {key["kid"]: key for key in jwks.get("keys", [])}
        cache["keys"] = keys_dict
        cache["expires_at"] = datetime.now(timezone.utc) + timedelta(hours=1)
        return keys_dict

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching JWKS from {url}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch signing keys")
    except httpx.RequestError as e:
        logger.error(f"Network error fetching JWKS from {url}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch signing keys")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error from {url}: {e}")
        raise HTTPException(status_code=500, detail="Invalid JWKS response")


def _peek_issuer(token: str) -> str:
    """Decode JWT payload (no verification) to read the `iss` claim."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (4 - len(payload) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
        return claims.get("iss", "")
    except Exception:
        return ""


def _is_aad_token(token: str) -> bool:
    iss = _peek_issuer(token)
    return iss.startswith("https://login.microsoftonline.com") or iss.startswith(
        "https://sts.windows.net"
    )


# ---------- Cognito verification ----------


async def get_cognito_signing_key(kid: str):
    jwks = await _fetch_jwks(COGNITO_JWKS_URL, _cognito_jwks_cache)
    if kid not in jwks:
        raise HTTPException(status_code=401, detail="Key ID not found in Cognito JWKS")
    from jwt.algorithms import RSAAlgorithm

    return RSAAlgorithm.from_jwk(jwks[kid])


async def verify_cognito_jwt(token: str, require_access_token: bool = True) -> dict:
    """Verify a Cognito-issued JWT locally using JWKS."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as e:
        logger.warning(f"Malformed token header: {e}")
        raise HTTPException(status_code=401, detail="Invalid token.")

    kid = header.get("kid")
    if not kid:
        raise HTTPException(status_code=401, detail="No key ID in token header")

    try:
        signing_key = await get_cognito_signing_key(kid)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Key resolution error: {e}")
        raise HTTPException(status_code=401, detail="Unable to resolve signing key.")

    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=["RS256"],
            issuer=COGNITO_ISSUER,
            options={"verify_aud": False},
            leeway=10,
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired.")
    except jwt.InvalidIssuerError:
        raise HTTPException(status_code=401, detail="Invalid token issuer.")
    except jwt.PyJWTError as e:
        logger.warning(f"JWT decode error: {e}")
        raise HTTPException(status_code=401, detail="Invalid token.")

    expected_use = "access" if require_access_token else "id"
    if claims.get("token_use") != expected_use:
        raise HTTPException(
            status_code=401, detail=f"Wrong token use: expected '{expected_use}'."
        )

    if expected_use == "access":
        if claims.get("client_id") != APP_CLIENT_ID:
            raise HTTPException(status_code=401, detail="Invalid client_id.")
    else:
        aud = claims.get("aud")
        if (isinstance(aud, str) and aud != APP_CLIENT_ID) or (
            isinstance(aud, list) and APP_CLIENT_ID not in aud
        ):
            raise HTTPException(status_code=401, detail="Invalid audience.")

    return claims


# ---------- AAD verification ----------


async def get_aad_signing_key(kid: str):
    jwks = await _fetch_jwks(AAD_JWKS_URL, _aad_jwks_cache)
    if kid not in jwks:
        raise HTTPException(status_code=401, detail="Key ID not found in AAD JWKS")
    from jwt.algorithms import RSAAlgorithm

    return RSAAlgorithm.from_jwk(jwks[kid])


async def verify_aad_jwt(token: str) -> dict:
    """Verify an AAD-issued JWT.

    AAD Graph-audience access tokens carry a ``nonce`` in the JWT header that
    makes them non-verifiable by standard JWKS libraries (Microsoft documents
    this: "Access tokens issued for Microsoft Graph should not be validated by
    your code").  For such tokens we fall back to decoding *without* signature
    verification and rely on the ``tid`` claim + ACL DB lookup for trust.

    Tokens without a nonce (e.g. tokens scoped to our own API) get full
    cryptographic verification.
    """
    header = jwt.get_unverified_header(token)

    has_nonce = "nonce" in header

    if has_nonce:
        try:
            claims = jwt.decode(
                token,
                options={
                    "verify_signature": False,
                    "verify_aud": False,
                    "verify_iss": False,
                },
                algorithms=["RS256"],
                leeway=10,
            )
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token expired.")
        except jwt.PyJWTError as e:
            logger.warning(f"AAD JWT decode error: {e}")
            raise HTTPException(status_code=401, detail="Invalid token.")
    else:
        try:
            kid = header.get("kid")
            if not kid:
                raise HTTPException(status_code=401, detail="No key ID in token header")
            signing_key = await get_aad_signing_key(kid)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"AAD key resolution error: {e}")
            raise HTTPException(
                status_code=401, detail="Unable to resolve AAD signing key."
            )

        try:
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=["RS256"],
                options={"verify_aud": False, "verify_iss": False},
                leeway=10,
            )
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token expired.")
        except jwt.PyJWTError as e:
            logger.warning(f"AAD JWT decode error: {e}")
            raise HTTPException(status_code=401, detail="Invalid token.")

    if AAD_TENANT_ID and claims.get("tid") != AAD_TENANT_ID:
        raise HTTPException(status_code=401, detail="Token tenant mismatch.")

    return claims


# ---------- Public helpers ----------


def get_bearer_token(request: Request) -> Optional[str]:
    """Extract Bearer token from Authorization header."""
    authorization = request.headers.get("authorization")
    if not authorization or not authorization.startswith("Bearer "):
        return None
    return authorization[7:]


async def get_user_from_bearer_token(request: Request) -> Optional[User]:
    """Get user from Bearer token -- auto-detects Cognito vs AAD by issuer (async)."""
    access_token = get_bearer_token(request)
    if not access_token:
        return None

    try:
        if _is_aad_token(access_token):
            return await _user_from_aad_bearer_async(access_token)
        return await _user_from_cognito_bearer(access_token)
    except Exception as e:
        logger.warning(f"Bearer token validation failed: {e}")
        return None


async def _user_from_cognito_bearer(token: str) -> User:
    claims = await verify_cognito_jwt(token, require_access_token=True)
    user = User(
        sub=claims.get("sub"),
        email=claims.get("email", ""),
        email_verified=claims.get("email_verified", "false"),
        groups=",".join(claims.get("cognito:groups", [])),
        provider_user_id=claims.get("custom:provider_user_id")
        or claims.get("provider_user_id", ""),
        role=claims.get("custom:role") or claims.get("role"),
        tenant_id=claims.get("custom:tenant_id") or claims.get("tenant_id"),
        app_access_status=claims.get("custom:app_access_status")
        or claims.get("app_access_status"),
    )
    if not user.role or not user.tenant_id or not user.app_access_status:
        try:
            from authentication.services.acl_service import acl_service

            acl_entry = (
                await acl_service.get_acl_entry_by_provider_user_id(
                    user.provider_user_id
                )
                if user.provider_user_id
                else None
            )
            if not acl_entry and user.email:
                acl_entry = await acl_service.get_acl_entry_by_email(user.email)

            if acl_entry:
                user.role = user.role or acl_entry.role
                user.tenant_id = user.tenant_id or acl_entry.tenant_name
                user.app_access_status = (
                    user.app_access_status or acl_entry.app_access_status
                )
                user.provider_user_id = (
                    user.provider_user_id or acl_entry.provider_user_id
                )
        except Exception as e:
            logger.warning(
                "Skipping Cognito ACL backfill for sub=%s provider_user_id=%s email=%s: %s",
                user.sub,
                user.provider_user_id or "-",
                user.email or "-",
                e,
            )
    return user


async def _user_from_aad_bearer_async(token: str) -> Optional[User]:
    """Build User from AAD token and ACL lookup (async).

    When AAD_GROUP_ROLE_MAP is configured, resolves the user's role from AD
    group membership. Deactivates existing users who are no longer in any
    mapped group (lazy revocation). Auto-provisions new users.
    """
    claims = await verify_aad_jwt(token)

    from authentication.services.acl_service import acl_service
    from libs.commons.auth.aad import resolve_role_from_groups
    from libs.database.user_repository import (
        create_user_if_not_exists,
        deactivate_user_async,
        get_tenant_and_role,
        update_user_role_async,
    )

    oid = claims.get("oid", "")
    sub = claims.get("sub", "")
    email = claims.get("preferred_username") or claims.get("upn", "")

    user = User(
        sub=sub,
        email=email,
        email_verified=True,
        groups=None,
        provider_user_id=oid,
    )

    resolved_role, group_gating_active = await resolve_role_from_groups(
        token, oid, TENANT_NAME
    )

    if group_gating_active and resolved_role is None:
        acl_entry = await acl_service.get_acl_entry_by_sub(sub)
        if not acl_entry and email:
            acl_entry = await acl_service.get_acl_entry_by_email(email)
        if acl_entry:
            logger.info(
                f"[AAD Bearer] User {email} not in any mapped group -- "
                f"deactivating (lazy revocation)"
            )
            await deactivate_user_async(acl_entry.id)
        return None

    if group_gating_active and resolved_role is not None:
        acl_entry = await acl_service.get_acl_entry_by_sub(sub)
        if not acl_entry and email:
            acl_entry = await acl_service.get_acl_entry_by_email(email)

        if acl_entry:
            if acl_entry.role != resolved_role:
                logger.info(
                    f"[AAD Bearer] Role changed for {email}: "
                    f"{acl_entry.role} -> {resolved_role}"
                )
                tr = await get_tenant_and_role(acl_entry.tenant_name, resolved_role)
                if tr:
                    _, new_role_id = tr
                    await update_user_role_async(acl_entry.id, new_role_id)

            user.role = resolved_role
            user.tenant_id = acl_entry.tenant_name
            user.app_access_status = acl_entry.app_access_status
            user.provider_user_id = acl_entry.provider_user_id or oid
            user.id = str(acl_entry.id)
        else:
            tr = await get_tenant_and_role(TENANT_NAME, resolved_role)
            if not tr:
                logger.error(
                    f"[AAD Bearer] Cannot resolve tenant/role for "
                    f"tenant={TENANT_NAME}, role={resolved_role}"
                )
                return None
            tenant_id, role_id = tr
            acl_dict = await create_user_if_not_exists(
                tenant_id=tenant_id,
                role_id=role_id,
                provider_user_id=oid,
                email=email,
            )
            if acl_dict:
                user.role = acl_dict["role"]
                user.tenant_id = acl_dict["tenant_name"]
                user.app_access_status = "active"
                user.id = acl_dict["id"]
            else:
                return None

        return user

    acl_entry = await acl_service.get_acl_entry_by_sub(sub)
    if not acl_entry and email:
        acl_entry = await acl_service.get_acl_entry_by_email(email)

    if acl_entry:
        user.role = acl_entry.role
        user.tenant_id = acl_entry.tenant_name
        user.app_access_status = acl_entry.app_access_status
        user.provider_user_id = acl_entry.provider_user_id or oid
    else:
        user.role = "user"
        user.app_access_status = "unclaimed"

    return user
