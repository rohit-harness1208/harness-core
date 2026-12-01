"""Text processing utilities for voice transcripts and messages.

Copied from ``libs/utils/text_processing.py``. Changes: the client's rules come
from its pack (``TextNormalizer`` via ``client_extensions``, the old
``get_text_processing_provider`` with its errors); the fallback tenant is the
deployment's data tenant (``tenant_key()``; the pack lookup by it picks this
deployment's own pack) instead of a raw ``TENANT_NAME`` read; the
``optional_kwargs`` helper is tenancy's copy.
"""

import re
from typing import Optional

from libs.logging.logging import get_logger

from control_plane.tenancy.domain.optional_kwargs import optional_kwargs
from control_plane.tenancy.domain.text_normalizer import TextNormalizer
from control_plane.tenancy.services.extensions import client_extensions
from control_plane.tenancy.services.tenant_context import tenant_key

logger = get_logger(__name__)


def replace_medical_terms(
    text: Optional[str], tenant_id: Optional[str] = None, *, s2s_enabled: bool = False
) -> Optional[str]:
    """
    Apply tenant-specific text replacements (e.g. STT corrections).

    Falls back gracefully if no provider is found or tenant_id is unavailable.

    Args:
        text: The text to process.
        s2s_enabled: Originating call snapshot; False for ordinary text/classic calls.
        tenant_id: Tenant identifier. If omitted, falls back to the deployment's.

    Returns:
        The text with tenant replacements applied, or the original text if no
        provider is registered or text is not a string.
    """
    if not text or not isinstance(text, str):
        return text

    resolved_tenant_id = tenant_id
    try:
        resolved_tenant_id = tenant_id or tenant_key()
        provider = client_extensions(resolved_tenant_id).get(TextNormalizer)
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
