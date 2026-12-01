"""Copied from ``libs/notifications/system_variables_constants.py``; unchanged apart from imports."""

from libs.data_models.notification.notification_models import SystemVariable

SYSTEM_VARIABLES = [
    SystemVariable(
        key="user_name",
        type="string",
        description="User's full name from TAM data (first_name + last_name)",
        source="tam_seeder",
    ),
    SystemVariable(
        key="user_first_name",
        type="string",
        description="User's first name from TAM data",
        source="tam_seeder",
    ),
    SystemVariable(
        key="user_last_name",
        type="string",
        description="User's last name from TAM data",
        source="tam_seeder",
    ),
    SystemVariable(
        key="user_email",
        type="string",
        description="User's email address from Cognito",
        source="cognito",
    ),
    SystemVariable(
        key="user_id",
        type="string",
        description="User's Cognito sub (user ID)",
        source="cognito",
    ),
    SystemVariable(
        key="tenant",
        type="string",
        description="User's tenant from TAM data",
        source="tam_seeder",
    ),
    SystemVariable(
        key="team_code",
        type="string",
        description="User's team code from TAM data",
        source="tam_seeder",
    ),
    SystemVariable(
        key="unix_id",
        type="string",
        description="User's unix ID from TAM data",
        source="tam_seeder",
    ),
]
