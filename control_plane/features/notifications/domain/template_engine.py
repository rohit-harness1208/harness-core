"""Copied from ``libs/notifications/template_engine.py``; unchanged apart from imports."""

import re
from typing import Any, Callable, Dict


class TemplateEngine:
    """
    Template engine for Python notification templates.
    Supports Jinja2-style variable interpolation using {{ variable }} syntax
    with optional default values: {{ variable | default('value') }}
    """

    @staticmethod
    def compile(template_string: str) -> Callable[[Dict[str, Any]], str]:
        """
        Compile a template string into a function that can render with variables.

        Args:
            template_string: Template string with {{ }} interpolations

        Returns:
            Function that takes variables dict and returns rendered string
        """

        def render(variables: Dict[str, Any] = None) -> str:
            if variables is None:
                variables = {}

            return TemplateEngine.render(template_string, variables)

        return render

    @staticmethod
    def render(template_string: str, variables: Dict[str, Any] = None) -> str:
        """
        Render a template string with variables using Jinja2-style {{ }} syntax.

        Args:
            template_string: Template string with {{ }} interpolations
            variables: Dictionary of variables to interpolate

        Returns:
            Rendered string
        """
        if variables is None:
            variables = {}

        # Handle Jinja2-style {{ }} interpolations with optional default values
        # Pattern matches:
        # - {{ variable_name }}
        # - {{ variable_name | default('default_value') }}
        # - {{ variable_name | default("default_value") }}
        jinja_pattern = (
            r"\{\{\s*([^|}\s]+)(?:\s*\|\s*default\((['\"])([^'\"]*)\2\)\s*)?\s*\}\}"
        )

        def replace_jinja_interpolation(match):
            var_name = match.group(1).strip()
            default_value = match.group(3) if match.group(3) is not None else ""

            # Handle nested properties like obj.prop
            if "." in var_name:
                parts = var_name.split(".")
                value = variables
                for part in parts:
                    if isinstance(value, dict) and part in value:
                        value = value[part]
                    else:
                        value = None
                        break
                return (
                    str(value) if value is not None and value != "" else default_value
                )
            else:
                value = variables.get(var_name)
                return (
                    str(value) if value is not None and value != "" else default_value
                )

        return re.sub(jinja_pattern, replace_jinja_interpolation, template_string)


class NotificationTemplate:
    """
    Compiled notification template that can be called with variables.
    """

    def __init__(self, template_string: str):
        self.template_string = template_string
        self.compiled = TemplateEngine.compile(template_string)

    def __call__(self, variables: Dict[str, Any] = None) -> str:
        return self.compiled(variables)


def template(template_string: str) -> NotificationTemplate:
    """
    Create a notification template function using Jinja2-style {{ }} syntax.

    Args:
        template_string: Template string with {{ }} interpolations

    Returns:
        Template function that can be called with variables
    """
    return NotificationTemplate(template_string)


# Alias for backward compatibility
_ = type("_", (), {"template": template})()
