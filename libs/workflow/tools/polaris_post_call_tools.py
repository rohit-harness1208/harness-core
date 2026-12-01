"""
Polaris post-call tools: search and fetch Gene's post-call sessions from Postgres.

ENG-465 Phase 1 — summary-first, transcript out of scope. The agent injects
`tenant_name` via _tool_node before invocation; the LLM never sees it.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any, Optional

from langchain_core.tools import InjectedToolArg, tool

from libs.database.polaris_post_call_repository import (
    get_post_call_session as _get_session,
)
from libs.database.polaris_post_call_repository import (
    search_post_call_sessions as _search_sessions,
)
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _parse_iso_date(value: Optional[str], *, field: str) -> Optional[datetime]:
    """Parse an ISO-8601 date/datetime; return None on bad input (logged)."""
    if not value:
        return None
    try:
        # fromisoformat handles both 'YYYY-MM-DD' and full datetime strings.
        return datetime.fromisoformat(value)
    except ValueError:
        logger.warning(
            "[polaris.post_call.tool] could not parse %s=%r as ISO date — ignoring",
            field,
            value,
        )
        return None


def _format_session_summary(session: dict[str, Any]) -> str:
    """Compact XML-style block for one session — matches sibling tools' style."""
    lines = [f'<session id="{session.get("session_id")}">']
    for key in (
        "session_type",
        "provider_user_id",
        "created_at",
        "meeting_date",
        "meeting_duration_minutes",
        "ae_flag",
        "pc_flag",
    ):
        val = session.get(key)
        if val is not None:
            lines.append(f"  {key}: {val}")
    hcps = session.get("hcps") or []
    if hcps:
        lines.append("  <hcps>")
        for h in hcps:
            lines.append(
                f"    - {h.get('hcp_name')} (mdm_id={h.get('hcp_mdm_id')}, "
                f"site_id={h.get('hcp_site_id')})"
            )
        lines.append("  </hcps>")
    brands = session.get("brands")
    if brands:
        lines.append(f"  brands: {brands}")
    summary = session.get("conversation_summary")
    if summary:
        lines.append("  <conversation_summary>")
        lines.append(f"  {summary}")
        lines.append("  </conversation_summary>")
    lines.append("</session>")
    return "\n".join(lines)


search_post_call_sessions_instructions = """\
- Use search_post_call_sessions to retrieve Gene Harness post-call session summaries from the database.
- Filters (all optional; combine as needed):
    - start_date / end_date: ISO-8601 (e.g. "2026-04-01") — bounds session created_at.
    - provider_user_id: rep TAM id — use when the question targets a specific rep.
    - hcp_mdm_id: only sessions whose hcps[] contains this id (already-resolved id).
    - hcp_site_id: only sessions whose hcps[] contains this site id.
    - summary_contains: case-insensitive substring against the conversation summary.
    - limit: 1-50, default 25 — keep low to preserve context.
- This tool is for "what did reps say" / Harness log / themes-from-voice questions. For breadth questions across CRM data, use search_crm_interactions.
- Disambiguation rule: if you have an HCP/site NAME (not an id), call search_hcp_by_name or search_site_by_name FIRST and confirm with the user when multiple candidates score similarly. Never run an HCP/site-scoped rollup on an unconfirmed name.
- The result is summary-only by design (Phase 1). Do not assume transcript access.
"""


@tool(description=search_post_call_sessions_instructions)
async def search_post_call_sessions(
    tenant_name: Annotated[str, InjectedToolArg],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    provider_user_id: Optional[str] = None,
    hcp_mdm_id: Optional[str] = None,
    hcp_site_id: Optional[str] = None,
    summary_contains: Optional[str] = None,
    limit: Optional[int] = None,
):
    """Search Gene post-call sessions, tenant-scoped via the caller's tenant."""
    logger.info(
        "[tool.search_post_call_sessions] tenant=%s start=%s end=%s rep=%s "
        "hcp_mdm=%s site=%s summary_q=%r limit=%s",
        tenant_name,
        start_date,
        end_date,
        provider_user_id,
        hcp_mdm_id,
        hcp_site_id,
        summary_contains,
        limit,
    )

    sessions = await _search_sessions(
        tenant_name,
        start_date=_parse_iso_date(start_date, field="start_date"),
        end_date=_parse_iso_date(end_date, field="end_date"),
        provider_user_id=provider_user_id,
        hcp_mdm_id=hcp_mdm_id,
        hcp_site_id=hcp_site_id,
        summary_contains=summary_contains,
        limit=limit,
    )

    if not sessions:
        return {
            "context": (
                '<post_call_search_result count="0">\n'
                "  No post-call sessions matched the provided filters.\n"
                "</post_call_search_result>"
            ),
            "extra_kwargs": {"tool_display_name": "Searching post-call sessions"},
        }

    body = "\n".join(_format_session_summary(s) for s in sessions)
    return {
        "context": (
            f'<post_call_search_result count="{len(sessions)}">\n{body}\n'
            f"</post_call_search_result>"
        ),
        "extra_kwargs": {"tool_display_name": "Searching post-call sessions"},
    }


get_post_call_session_instructions = """\
- Use get_post_call_session when you already have a session_id (e.g. from search_post_call_sessions) and want full structured detail for that session: summary, raw_summary, all meeting fields, log_rating, compliance flags, hcps, brands.
- This is summary-only (Phase 1) — no transcript or run/message data.
- Always cite the session_id when you reference content from this result.
"""


@tool(description=get_post_call_session_instructions)
async def get_post_call_session(
    tenant_name: Annotated[str, InjectedToolArg],
    session_id: str,
):
    """Fetch one tenant-scoped post-call session by id."""
    logger.info(
        "[tool.get_post_call_session] tenant=%s session_id=%s",
        tenant_name,
        session_id,
    )

    session = await _get_session(tenant_name, session_id)
    if not session:
        return {
            "context": (f'<post_call_session_not_found session_id="{session_id}"/>'),
            "extra_kwargs": {"tool_display_name": "Loading post-call session"},
        }

    return {
        "context": (
            f'<post_call_session id="{session_id}">\n'
            f"{json.dumps(session, indent=2, default=str)}\n"
            f"</post_call_session>"
        ),
        "extra_kwargs": {"tool_display_name": "Loading post-call session"},
    }
