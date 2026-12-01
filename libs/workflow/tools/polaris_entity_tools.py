"""
Polaris entity-resolver tools: name -> candidate list.

ENG-465: ambiguous names ALWAYS go through these resolvers + user confirmation
before any HCP/site-scoped rollup. The agent's prompt enforces the
disambiguation step.
"""

from __future__ import annotations

import json
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg, tool

from libs.database.polaris_entity_resolver import (
    search_hcp_by_name as _resolve_hcp,
)
from libs.database.polaris_entity_resolver import (
    search_site_by_name as _resolve_site,
)
from libs.logging.logging import get_logger

logger = get_logger(__name__)


search_hcp_by_name_instructions = """\
- Use search_hcp_by_name to convert a typed HCP name into one or more candidate HCP records (hcp_id + display fields + match_score).
- ALWAYS call this before search_post_call_sessions(hcp_mdm_id=...) or search_crm_interactions(hcp_id=...) when the user gave you a name. Never guess an id.
- If 2+ candidates score similarly (e.g. within ~10 points), present them to the user and ask which one they meant. Only run the scoped query after the user confirms a single hcp_id.
- top_n: 1-10, default 5.
"""


@tool(description=search_hcp_by_name_instructions)
async def search_hcp_by_name(
    tenant_name: Annotated[str, InjectedToolArg],
    name: str,
    top_n: Optional[int] = None,
):
    """Return tenant-scoped HCP candidates ranked by fuzzy match score."""
    logger.info(
        "[tool.search_hcp_by_name] tenant=%s name=%r top_n=%s",
        tenant_name,
        name,
        top_n,
    )

    candidates = await _resolve_hcp(tenant_name, name, top_n=top_n)
    if not candidates:
        return {
            "context": (
                f'<hcp_resolver query="{name}" count="0">\n'
                "  No HCP candidates found for this name in the caller's tenant.\n"
                "</hcp_resolver>"
            ),
            "extra_kwargs": {"tool_display_name": "Resolving HCP name"},
        }

    return {
        "context": (
            f'<hcp_resolver query="{name}" count="{len(candidates)}">\n'
            f"{json.dumps(candidates, indent=2, default=str)}\n"
            f"</hcp_resolver>"
        ),
        "extra_kwargs": {"tool_display_name": "Resolving HCP name"},
    }


search_site_by_name_instructions = """\
- Use search_site_by_name to convert a typed site/clinic/hospital name into candidate site records (site_id + display fields + match_score).
- ALWAYS call this before search_post_call_sessions(hcp_site_id=...) or search_crm_interactions(site_id=...) when the user gave you a name.
- Disambiguate with the user when multiple candidates score comparably.
- top_n: 1-10, default 5.
"""


@tool(description=search_site_by_name_instructions)
async def search_site_by_name(
    tenant_name: Annotated[str, InjectedToolArg],
    name: str,
    top_n: Optional[int] = None,
):
    """Return tenant-scoped site candidates ranked by fuzzy match score."""
    logger.info(
        "[tool.search_site_by_name] tenant=%s name=%r top_n=%s",
        tenant_name,
        name,
        top_n,
    )

    candidates = await _resolve_site(tenant_name, name, top_n=top_n)
    if not candidates:
        return {
            "context": (
                f'<site_resolver query="{name}" count="0">\n'
                "  No site candidates found for this name in the caller's tenant.\n"
                "</site_resolver>"
            ),
            "extra_kwargs": {"tool_display_name": "Resolving site name"},
        }

    return {
        "context": (
            f'<site_resolver query="{name}" count="{len(candidates)}">\n'
            f"{json.dumps(candidates, indent=2, default=str)}\n"
            f"</site_resolver>"
        ),
        "extra_kwargs": {"tool_display_name": "Resolving site name"},
    }
