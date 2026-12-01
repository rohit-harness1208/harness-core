"""
Polaris CRM tools: parameterized reads of HCP interactions for Polaris.

ENG-465 — DB-backed reads for breadth/CRM questions. These tools coexist with
the python_executor + CSV path; they do NOT replace it for charting or heavy
group-bys, only feed it (resolved ids + date windows).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any, Optional

from langchain_core.tools import InjectedToolArg, tool

from libs.database.polaris_crm_repository import (
    get_crm_interaction as _get_interaction,
)
from libs.database.polaris_crm_repository import (
    search_crm_interactions as _search_interactions,
)
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _parse_iso_date(value: Optional[str], *, field: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        logger.warning(
            "[polaris.crm.tool] could not parse %s=%r as ISO date — ignoring",
            field,
            value,
        )
        return None


def _format_interaction(row: dict[str, Any]) -> str:
    lines = [f'<interaction id="{row.get("interaction_id")}">']
    for key in (
        "interaction_ts",
        "interaction_type",
        "topic",
        "source_persona_name",
        "source_product_name",
        "source_system",
        "hcp_id",
        "hcp_name",
        "site_id",
        "site_name",
        "user_id",
    ):
        val = row.get(key)
        if val is not None:
            lines.append(f"  {key}: {val}")
    notes = row.get("notes")
    if notes:
        lines.append("  <notes>")
        lines.append(f"  {notes}")
        lines.append("  </notes>")
    insight = row.get("insight_text")
    if insight:
        lines.append("  <insight>")
        lines.append(f"  {insight}")
        lines.append("  </insight>")
    lines.append("</interaction>")
    return "\n".join(lines)


search_crm_interactions_instructions = """\
- Use search_crm_interactions for breadth/market questions over the CRM hcp_interactions table: "across HCPs", "logged interactions last month", "what insight did reps capture", interaction-type cuts, etc.
- Filters (all optional; combine):
    - start_date / end_date: ISO-8601 — bounds interaction_ts.
    - hcp_id / site_id / user_id: ALREADY-RESOLVED UUIDs. Resolve names via search_hcp_by_name / search_site_by_name first.
    - interaction_type: e.g. "in_person", "phone".
    - topic_contains, notes_contains: case-insensitive substring filters.
    - limit: 1-50, default 25.
- Pair with python_executor + the local CSVs for charts: resolve ids and a date window with this tool, then feed those filters into python_executor on fact_hcp_interactions.csv. Do NOT chart from this tool's output directly — it returns row-level detail, not aggregates.
- For "what did reps say in the call" / post-call themes, prefer search_post_call_sessions instead.
"""


@tool(description=search_crm_interactions_instructions)
async def search_crm_interactions(
    tenant_name: Annotated[str, InjectedToolArg],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    hcp_id: Optional[str] = None,
    site_id: Optional[str] = None,
    user_id: Optional[str] = None,
    interaction_type: Optional[str] = None,
    topic_contains: Optional[str] = None,
    notes_contains: Optional[str] = None,
    limit: Optional[int] = None,
):
    """Tenant-scoped search over hcp_interactions, joined with hcp + site."""
    logger.info(
        "[tool.search_crm_interactions] tenant=%s start=%s end=%s hcp=%s site=%s "
        "user=%s type=%s topic_q=%r notes_q=%r limit=%s",
        tenant_name,
        start_date,
        end_date,
        hcp_id,
        site_id,
        user_id,
        interaction_type,
        topic_contains,
        notes_contains,
        limit,
    )

    rows = await _search_interactions(
        tenant_name,
        start_date=_parse_iso_date(start_date, field="start_date"),
        end_date=_parse_iso_date(end_date, field="end_date"),
        hcp_id=hcp_id,
        site_id=site_id,
        user_id=user_id,
        interaction_type=interaction_type,
        topic_contains=topic_contains,
        notes_contains=notes_contains,
        limit=limit,
    )

    if not rows:
        return {
            "context": (
                '<crm_search_result count="0">\n'
                "  No CRM interactions matched the provided filters.\n"
                "</crm_search_result>"
            ),
            "extra_kwargs": {"tool_display_name": "Searching CRM interactions"},
        }

    body = "\n".join(_format_interaction(r) for r in rows)
    return {
        "context": (
            f'<crm_search_result count="{len(rows)}">\n{body}\n</crm_search_result>'
        ),
        "extra_kwargs": {"tool_display_name": "Searching CRM interactions"},
    }


get_crm_interaction_instructions = """\
- Use get_crm_interaction with an interaction_id (UUID) to fetch one CRM interaction with full detail and joined HCP/site fields.
- Always cite interaction_id when referencing the result.
"""


@tool(description=get_crm_interaction_instructions)
async def get_crm_interaction(
    tenant_name: Annotated[str, InjectedToolArg],
    interaction_id: str,
):
    """Fetch one tenant-scoped CRM interaction by id."""
    logger.info(
        "[tool.get_crm_interaction] tenant=%s interaction_id=%s",
        tenant_name,
        interaction_id,
    )

    row = await _get_interaction(tenant_name, interaction_id)
    if not row:
        return {
            "context": (
                f'<crm_interaction_not_found interaction_id="{interaction_id}"/>'
            ),
            "extra_kwargs": {"tool_display_name": "Loading CRM interaction"},
        }

    return {
        "context": (
            f'<crm_interaction id="{interaction_id}">\n'
            f"{json.dumps(row, indent=2, default=str)}\n"
            f"</crm_interaction>"
        ),
        "extra_kwargs": {"tool_display_name": "Loading CRM interaction"},
    }
