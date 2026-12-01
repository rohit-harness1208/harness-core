"""
System Variables Service

Manages system-defined variables that can be automatically resolved in notification templates.

Copied from ``admin/services/system_variables_service.py``; unchanged apart from imports.
"""

from typing import Dict, List

from libs.logging.logging import get_logger

from control_plane.features.notifications.domain.system_variables import (
    SYSTEM_VARIABLES,
)

logger = get_logger(__name__)


class SystemVariablesService:
    """Service for managing and resolving system variables."""

    def get_available_variables(self) -> List[Dict[str, str]]:
        """
        Get list of all available system variables.

        Returns:
            List of variable definitions in API format
        """
        return [
            {
                "key": var.key,
                "type": var.type,
                "description": var.description,
                "source": var.source,
            }
            for var in SYSTEM_VARIABLES
        ]
