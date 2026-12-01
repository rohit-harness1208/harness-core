"""Copied from ``libs/notifications/notification_variable_resolver.py``; unchanged apart from imports."""

import asyncio
import re
from typing import Any, Dict, List, Optional

from libs.commons.auth.cognito import CognitoAuth
from libs.logging.logging import get_logger

from control_plane.features.notifications.domain.system_variables import (
    SYSTEM_VARIABLES,
)
from control_plane.tenancy import client_user_directory

logger = get_logger(__name__)
cognito = CognitoAuth()


def extract_variables_from_template(template_string: str) -> List[str]:
    """
    Extract variable names from a template string.

    Args:
        template_string: Template with {{ variable }} syntax

    Returns:
        List of variable names found in the template
    """
    # Pattern to match {{ variable_name }} syntax
    pattern = r"\{\{\s*([^|}\s]+)(?:\s*\|[^}]*)?\s*\}\}"
    matches = re.findall(pattern, template_string)
    return [match.strip() for match in matches]


def get_system_variables_in_template(template_string: str) -> List[str]:
    """
    Get list of system variables that are used in a template.

    Args:
        template_string: Template with {{ variable }} syntax

    Returns:
        List of system variable names found in the template
    """
    template_variables = extract_variables_from_template(template_string)
    system_variable_keys = {var.key for var in SYSTEM_VARIABLES}

    return [var for var in template_variables if var in system_variable_keys]


async def resolve_system_variables(
    user_id: str, template_string: str, tenant: str
) -> Dict[str, Any]:
    """
    Resolve system variables for a given user and template.

    Args:
        user_id: Cognito user ID (sub)
        template_string: Template containing variables to resolve
        tenant: Tenant identifier

    Returns:
        Dictionary mapping variable names to their resolved values
    """
    system_vars_in_template = get_system_variables_in_template(template_string)

    if not system_vars_in_template:
        return {}

    resolved_variables = {}

    # Get TAM data if needed
    tam_data = None
    tam_variables = [
        var
        for var in system_vars_in_template
        if any(sv.key == var and sv.source == "tam_seeder" for sv in SYSTEM_VARIABLES)
    ]

    if tam_variables:
        tam_data = await _get_tam_data_for_user(user_id, tenant)

    # Get Cognito data if needed
    cognito_data = None
    cognito_variables = [
        var
        for var in system_vars_in_template
        if any(sv.key == var and sv.source == "cognito" for sv in SYSTEM_VARIABLES)
    ]

    if cognito_variables:
        cognito_data = await _get_cognito_data_for_user(user_id)

    # Resolve each system variable
    for var_name in system_vars_in_template:
        try:
            value = await _resolve_single_variable(
                var_name, tam_data, cognito_data, user_id
            )
            if value is not None:
                resolved_variables[var_name] = value
            else:
                logger.warning(
                    f"Could not resolve system variable '{var_name}' for user {user_id}"
                )
                resolved_variables[var_name] = ""  # Default to empty string
        except Exception as e:
            logger.error(
                f"Error resolving system variable '{var_name}' for user {user_id}: {e}"
            )
            resolved_variables[var_name] = ""  # Default to empty string on error

    return resolved_variables


async def _get_tam_data_for_user(user_id: str, tenant: str) -> Optional[Dict]:
    """Get TAM data for a user by looking up their unix_id."""
    try:
        # First get the user's provider_user_id (unix_id) from Cognito
        cognito_user = await asyncio.to_thread(cognito.get_user_by_id, user_id)
        if not cognito_user or not cognito_user.provider_user_id:
            logger.warning(f"No provider_user_id found for user {user_id}")
            return None

        # Get TAM data using the provider_user_id as unix_id
        tam_data = client_user_directory(tenant).get_user_data(
            tenant, cognito_user.provider_user_id
        )
        if not tam_data:
            logger.warning(
                f"No TAM data found for user {cognito_user.provider_user_id} in tenant {tenant}"
            )
            return {
                "first_name": cognito_user.provider_user_id,
                "last_name": "",
            }
            return None

        return tam_data
    except Exception as e:
        logger.error(f"Error getting TAM data for user {user_id}: {e}")
        return None


async def _get_cognito_data_for_user(user_id: str) -> Optional[Dict]:
    """Get Cognito data for a user."""
    try:
        cognito_user = await asyncio.to_thread(cognito.get_user_by_id, user_id)
        if not cognito_user:
            logger.warning(f"No Cognito data found for user {user_id}")
            return None

        return {
            "sub": cognito_user.sub,
            "email": cognito_user.email,
            "email_verified": cognito_user.email_verified,
            "groups": cognito_user.groups,
            "provider_user_id": cognito_user.provider_user_id,
        }
    except Exception as e:
        logger.error(f"Error getting Cognito data for user {user_id}: {e}")
        return None


async def _resolve_single_variable(
    var_name: str,
    tam_data: Optional[Dict],
    cognito_data: Optional[Dict],
    user_id: str,
) -> Optional[str]:
    """Resolve a single system variable."""
    if var_name == "user_name":
        if tam_data:
            first_name = tam_data.get("first_name", "").strip()
            last_name = tam_data.get("last_name", "").strip()
            if first_name and last_name:
                return f"{first_name} {last_name}"
            elif first_name:
                return first_name
            elif last_name:
                return last_name
        return None

    elif var_name == "user_first_name":
        return tam_data.get("first_name", "").strip() if tam_data else None

    elif var_name == "user_last_name":
        return tam_data.get("last_name", "").strip() if tam_data else None

    elif var_name == "user_email":
        return cognito_data.get("email", "").strip() if cognito_data else None

    elif var_name == "user_id":
        return user_id

    elif var_name == "tenant":
        return tam_data.get("tenant", "").strip() if tam_data else None

    elif var_name == "team_code":
        return tam_data.get("team_code", "").strip() if tam_data else None

    elif var_name == "unix_id":
        return tam_data.get("unix_id", "").strip() if tam_data else None

    else:
        logger.warning(f"Unknown system variable: {var_name}")
        return None
