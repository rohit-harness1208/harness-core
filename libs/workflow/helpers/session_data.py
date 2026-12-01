"""
Shared helpers for fetching session and run data used by WorkflowProvider implementations.
"""

from typing import Dict, List, Optional

from libs.logging.logging import get_logger
from libs.tenant_contract.registry import get_user_seeder_provider

logger = get_logger(__name__)


def get_session_data(session_id: str) -> Dict:
    """Get session data from PostgreSQL."""
    if not session_id:
        return {}
    try:
        from libs.database.session_repository import get_by_session_id

        data = get_by_session_id(session_id)
        return data if data else {}
    except Exception as e:
        logger.error(f"Error getting session data for {session_id}: {e}")
        return {}


def get_all_session_messages(session_id: str) -> List[Dict]:
    """Get all messages from all runs in the session, ordered chronologically."""
    if not session_id:
        return []
    try:
        from libs.database.run_repository import list_by_session_id

        runs = list_by_session_id(session_id)
        all_messages = []
        for run in runs:
            data = run.get("data", {})
            run_id = run.get("runId")
            run_type = data.get("run_type", "unknown")
            for message in data.get("messages", []):
                message_copy = message.copy()
                message_copy["run_id"] = run_id
                message_copy["run_type"] = run_type
                all_messages.append(message_copy)
        logger.debug(
            f"Retrieved {len(all_messages)} messages from {len(runs)} runs for session {session_id}"
        )
        return all_messages
    except Exception as e:
        logger.error(f"Error getting session messages for {session_id}: {e}")
        return []


def get_tam_name(provider_user_id: str, tenant_id: Optional[str]) -> str:
    """Get TAM first name from provider user ID for the given tenant."""
    if not provider_user_id or not tenant_id:
        return ""
    try:
        seeder = get_user_seeder_provider(tenant_id)
        if seeder.user_exists(tenant_id, provider_user_id):
            user_data = seeder.get_user_data(tenant_id, provider_user_id)
            return (user_data or {}).get("first_name", "")
    except Exception as e:
        logger.warning(f"Could not get TAM name for {provider_user_id}: {e}")
    return ""
