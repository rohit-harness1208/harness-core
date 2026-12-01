import base64
import os
from dataclasses import dataclass
from typing import Optional

import boto3
import dotenv

from libs.logging.logging import get_logger

from .http_client import get_http_client

dotenv.load_dotenv()

logger = get_logger(__name__)


@dataclass
class Tokens:
    access_token: str
    id_token: str
    refresh_token: str
    expires_in: int = 3600  # Default: 1 hour (Cognito's default for access tokens)


@dataclass
class User:
    sub: str
    email: str
    email_verified: bool = False
    groups: Optional[str] = None
    provider_user_id: Optional[str] = None
    role: Optional[str] = None
    tenant_id: Optional[str] = None
    app_access_status: Optional[str] = None
    id: Optional[str] = None  # users table UUID (populated from ACL on login)


class CognitoAuth:
    def __init__(self):
        self.user_pool_id = os.getenv("COGNITO_USER_POOL_ID")
        self.client_id = os.getenv("COGNITO_CLIENT_ID")
        self.client_secret = os.getenv("COGNITO_CLIENT_SECRET")
        self.domain = os.getenv("COGNITO_DOMAIN")
        self.region = os.getenv("AWS_REGION", "us-west-2")

        # Initialize Cognito IDP client for admin operations
        self._cognito_client = None

        # Build endpoints
        self.token_url = f"https://{self.domain}/oauth2/token"
        self.userinfo_url = f"https://{self.domain}/oauth2/userInfo"
        self.revoke_url = f"https://{self.domain}/oauth2/revoke"

    def _get_cognito_client(self):
        """Get Cognito IDP client with lazy initialization"""
        if self._cognito_client is None:
            self._cognito_client = boto3.client("cognito-idp", region_name=self.region)
        return self._cognito_client

    def _auth_header(self) -> str:
        """Create Basic Auth header"""
        credentials = f"{self.client_id}:{self.client_secret}"
        encoded = base64.b64encode(credentials.encode()).decode()
        return f"Basic {encoded}"

    async def exchange_code(self, code: str, redirect_uri: str) -> Tokens:
        """Exchange authorization code for tokens"""
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": self._auth_header(),
        }

        data = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "code": code,
            "redirect_uri": redirect_uri,
        }

        client = get_http_client()
        response = await client.post(self.token_url, headers=headers, data=data)

        if response.status_code != 200:
            raise Exception(f"Token exchange failed: {response.text}")

        token_data = response.json()

        return Tokens(
            access_token=token_data["access_token"],
            id_token=token_data["id_token"],
            refresh_token=token_data["refresh_token"],
            expires_in=token_data.get("expires_in", 3600),
        )

    async def refresh_tokens(self, refresh_token: str) -> Tokens:
        """Refresh access token"""
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": self._auth_header(),
        }

        data = {
            "grant_type": "refresh_token",
            "client_id": self.client_id,
            "refresh_token": refresh_token,
        }

        client = get_http_client()
        response = await client.post(self.token_url, headers=headers, data=data)

        if response.status_code != 200:
            raise Exception(f"Token refresh failed: {response.text}")

        token_data = response.json()

        return Tokens(
            access_token=token_data["access_token"],
            id_token=token_data.get("id_token", ""),
            refresh_token=token_data.get("refresh_token", refresh_token),
            expires_in=token_data.get("expires_in", 3600),
        )

    async def get_user(self, access_token: str) -> User:
        """Get user info from access token"""
        headers = {"Authorization": f"Bearer {access_token}"}

        client = get_http_client()
        response = await client.get(self.userinfo_url, headers=headers)

        if response.status_code != 200:
            raise Exception(f"Failed to get user: {response.text}")

        user_data = response.json()

        return User(
            sub=user_data["sub"],
            email=user_data["email"],
            email_verified=user_data.get("email_verified", False),
            groups=user_data.get("custom:groups"),
            provider_user_id=user_data.get("custom:provider_user_id").lower()
            if user_data.get("custom:provider_user_id")
            else None,
            role=user_data.get("custom:role"),
            tenant_id=user_data.get("custom:tenant_id"),
            app_access_status=user_data.get("custom:app_access_status"),
        )

    async def revoke_token(self, refresh_token: str) -> bool:
        """Revoke refresh token"""
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": self._auth_header(),
        }

        data = {"token": refresh_token, "client_id": self.client_id}

        client = get_http_client()
        response = await client.post(self.revoke_url, headers=headers, data=data)
        return response.status_code == 200

    def get_user_by_id(self, user_id: str) -> Optional[User]:
        """Get user by user ID (sub) from Cognito User Pool.

        Uses boto3 (sync) — callers should wrap with asyncio.to_thread if in async context.
        """
        cognito_client = self._get_cognito_client()

        try:
            # Get user attributes using admin_get_user
            response = cognito_client.admin_get_user(
                UserPoolId=self.user_pool_id, Username=user_id
            )
            # Extract user attributes
            user_attributes = {}
            for attr in response.get("UserAttributes", []):
                user_attributes[attr["Name"]] = attr["Value"]

            # Extract provider_user_id from identities JSON
            provider_user_id = None
            identities_str = user_attributes.get("identities")
            if identities_str:
                try:
                    import json

                    identities = json.loads(identities_str)
                    if identities and len(identities) > 0:
                        # Get the userId from the first (primary) identity
                        provider_user_id = identities[0].get("userId")
                except (json.JSONDecodeError, KeyError, IndexError):
                    # If parsing fails, try to get from custom attribute
                    provider_user_id = user_attributes.get("custom:provider_user_id")

            return User(
                sub=user_attributes.get("sub", user_id),
                email=user_attributes.get("email", ""),
                email_verified=user_attributes.get("email_verified", "false").lower()
                == "true",
                groups=user_attributes.get("custom:groups"),
                provider_user_id=provider_user_id.lower() if provider_user_id else None,
                role=user_attributes.get("custom:role"),
                tenant_id=user_attributes.get("custom:tenant_id"),
                app_access_status=user_attributes.get("custom:app_access_status"),
            )

        except cognito_client.exceptions.UserNotFoundException:
            return None
        except Exception as e:
            logger.error(f"Error fetching user by ID {user_id}: {e}")
            return None

    def set_user_role(self, user_id: str, role: str) -> bool:
        """Set user role by updating the custom:role attribute in Cognito"""
        cognito_client = self._get_cognito_client()

        try:
            cognito_client.admin_update_user_attributes(
                UserPoolId=self.user_pool_id,
                Username=user_id,
                UserAttributes=[{"Name": "custom:role", "Value": role}],
            )
            return True
        except cognito_client.exceptions.UserNotFoundException:
            return False
        except Exception as e:
            logger.error(f"Error setting user role for {user_id}: {e}")
            return False

    def set_user_attributes(self, user_id: str, attributes: dict) -> bool:
        """
        Set multiple user attributes in Cognito

        Args:
            user_id: The user's sub (Cognito username)
            attributes: Dict of attribute names and values (e.g., {"role": "admin", "tenant_id": "123"})

        Returns:
            True if successful, False otherwise
        """
        cognito_client = self._get_cognito_client()

        try:
            # Build the UserAttributes list for Cognito
            user_attributes = []
            for key, value in attributes.items():
                if value is not None:  # Only set non-None values
                    # Add 'custom:' prefix for custom attributes
                    attribute_name = (
                        f"custom:{key}" if not key.startswith("custom:") else key
                    )
                    user_attributes.append(
                        {"Name": attribute_name, "Value": str(value)}
                    )

            if not user_attributes:
                return True  # Nothing to update

            cognito_client.admin_update_user_attributes(
                UserPoolId=self.user_pool_id,
                Username=user_id,
                UserAttributes=user_attributes,
            )
            return True
        except cognito_client.exceptions.UserNotFoundException:
            return False
        except Exception as e:
            logger.error(f"Error setting user attributes for {user_id}: {e}")
            return False


# Global instance
cognito = CognitoAuth()
