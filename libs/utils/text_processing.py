"""Text processing utilities for voice transcripts and messages."""

import os
import re
from typing import Optional

from libs.logging.logging import get_logger
from libs.tenant_contract.prompt_capabilities import optional_kwargs

logger = get_logger(__name__)


def replace_medical_terms(
    text: Optional[str], tenant_id: Optional[str] = None, *, s2s_enabled: bool = False
) -> Optional[str]:
    """
    Apply tenant-specific text replacements (e.g. STT corrections).

    Replacements are defined in libs.tenant_configs.<tenant_id>.text_processing
    and resolved via the tenant_contract registry. Falls back gracefully if
    no provider is found or tenant_id is unavailable.

    Args:
        text: The text to process.
        s2s_enabled: Originating call snapshot; False for ordinary text/classic calls.
        tenant_id: Tenant identifier. If omitted, falls back to TENANT_NAME env var.

    Returns:
        The text with tenant replacements applied, or the original text if no
        provider is registered or text is not a string.
    """
    if not text or not isinstance(text, str):
        return text

    resolved_tenant_id = tenant_id or os.getenv("TENANT_NAME", "")
    if not resolved_tenant_id:
        return text

    try:
        from libs.tenant_contract.registry import get_text_processing_provider

        provider = get_text_processing_provider(resolved_tenant_id)
        for pattern, replacement, flags in provider.get_text_replacements(
            resolved_tenant_id,
            **optional_kwargs(provider.get_text_replacements, s2s_enabled=s2s_enabled),
        ):
            text = re.sub(pattern, replacement, text, flags=flags)
    except (LookupError, ValueError):
        # No text_processing module registered for this tenant — skip silently
        pass
    except Exception as e:
        logger.warning(f"Text processing failed for tenant {resolved_tenant_id!r}: {e}")

    return text
