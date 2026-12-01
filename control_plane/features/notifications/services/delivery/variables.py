"""
Variable Resolver

Handles preparation and resolution of template variables for notifications.

Copied from ``processors/notification_processors/variable_resolver.py``.
Changes: the tenant is the deployment's data tenant (``tenant_key()``).
"""

from typing import Dict

from libs.logging.logging import get_logger

from control_plane.features.notifications.domain.data_models import NotificationConfig
from control_plane.features.notifications.domain.template_engine import TemplateEngine
from control_plane.features.notifications.services.variable_resolver import (
    resolve_system_variables,
)
from control_plane.tenancy import tenant_key

logger = get_logger(__name__)


class VariableResolver:
    """Handles template variable preparation and system variable resolution."""

    async def prepare_variables(self, config: NotificationConfig) -> Dict:
        """Prepare variables for template rendering."""
        variables = {}

        # Add notification variables
        if config.variables:
            variables.update(config.variables.model_dump(exclude_none=True))

        # Add references (for navigation params and template rendering)
        if config.references:
            variables.update(config.references)

        # Add user information
        if config.user_id:
            variables["user_id"] = config.user_id

        # Auto-resolve system variables for single user notifications
        if config.user_id and isinstance(config.user_id, str):
            try:
                (
                    resolved_title,
                    resolved_message,
                    system_vars,
                ) = await self._resolve_system_variables(config)

                # Add resolved title and message to variables
                if resolved_title:
                    variables["title"] = resolved_title
                if resolved_message:
                    variables["message"] = resolved_message

                # Add system variables (override template placeholders but not manually provided ones)
                # We need to check if the existing value is a template placeholder like {{variable_name}}
                for key, value in system_vars.items():
                    existing_value = variables.get(key)
                    # Override if key doesn't exist, or if existing value is a template placeholder
                    if key not in variables or (
                        isinstance(existing_value, str)
                        and existing_value.startswith("{{")
                        and existing_value.endswith("}}")
                        and key in existing_value
                    ):
                        variables[key] = value

            except Exception as e:
                logger.error(
                    f"Error auto-resolving system variables for user {config.user_id}: {e}"
                )
                # Fallback to original values
                self._add_fallback_variables(variables, config)
        else:
            # Add basic config fields if no system variable resolution
            self._add_fallback_variables(variables, config)

        return variables

    async def _resolve_system_variables(
        self, config: NotificationConfig
    ) -> tuple[str, str, Dict]:
        """Resolve system variables for title and message."""
        resolved_title = config.title
        resolved_message = config.message
        system_variables = {}

        if config.title or config.message:
            # Get template strings to check for system variables
            template_strings = []
            if config.title:
                template_strings.append(config.title)
            if config.message:
                template_strings.append(config.message)

            # Resolve system variables for all template strings combined
            combined_template = " ".join(template_strings)
            if combined_template.strip():
                tenant = tenant_key()
                if tenant:
                    system_variables = await resolve_system_variables(
                        user_id=config.user_id,
                        template_string=combined_template,
                        tenant=tenant,
                    )

                # Apply system variables to title and message using template engine
                if system_variables:
                    if config.title:
                        resolved_title = TemplateEngine.render(
                            config.title, system_variables
                        )
                    if config.message:
                        resolved_message = TemplateEngine.render(
                            config.message, system_variables
                        )

                    logger.info(
                        f"Auto-resolved {len(system_variables)} system variables for user {config.user_id}"
                    )

        return resolved_title, resolved_message, system_variables

    def _add_fallback_variables(self, variables: Dict, config: NotificationConfig):
        """Add fallback title and message variables."""
        if config.title:
            variables["title"] = config.title
        if config.message:
            variables["message"] = config.message
