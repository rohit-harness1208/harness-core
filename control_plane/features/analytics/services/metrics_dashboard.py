from datetime import date

_UI_DEFAULTS = {
    "chart_height_px": 280,
    "section_gap_px": 24,
    "table_pair_row_height": "min(42vh, 28rem)",
    "missing_table_columns_message": "This table block has no columns[]; add column keys to match each row object.",
    "insights_panel": {"header_theme": "brand"},
    "kpi_accent_palette": [
        {"accent_bar": "#6366f1", "accent_title": "#4338ca"},
        {"accent_bar": "#0ea5e9", "accent_title": "#0369a1"},
        {"accent_bar": "#10b981", "accent_title": "#065f46"},
        {"accent_bar": "#f59e0b", "accent_title": "#92400e"},
        {"accent_bar": "#8b5cf6", "accent_title": "#5b21b6"},
        {"accent_bar": "#f43f5e", "accent_title": "#9f1239"},
    ],
}


def _normalize_persona(persona: str | None) -> str:
    normalized = (persona or "tam").strip().lower()
    return normalized or "tam"


def _persona_label(persona: str | None) -> str:
    return _normalize_persona(persona).upper()


def _fmt_date(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


def _build_insights(
    *,
    active_count: int,
    avg_dau: int,
    pre_count: int,
    pre_users: list,
    post_count: int,
    crm_vai_sessions: int,
    crm_vai_users: int,
    never_count: int,
    never_users: list,
) -> list:
    insights = [
        {
            "type": "info",
            "theme": "info",
            "label": "Active Users This Week",
            "value": (
                f"{active_count} users were active this period, "
                f"with an average of {avg_dau} daily active users."
            ),
        }
    ]

    if pre_users:
        top = pre_users[:3]
        top_names = ", ".join(u["full_name"] for u in top)
        top_sessions = top[0].get("pre_call_count", 0)
        insights.append(
            {
                "type": "info",
                "theme": "success",
                "label": "Pre-Call Usage",
                "value": (
                    f"{pre_count} of {active_count} active users used Harness for pre-call preparation. "
                    f"{top_names} led with {top_sessions} session(s)."
                ),
            }
        )

    insights.append(
        {
            "type": "info",
            "theme": "neutral",
            "label": "Post-Call & CRM Usage",
            "value": (
                f"{post_count} users logged post-call sessions this period. "
                f"CRM activity through VAI totaled {crm_vai_sessions} session(s) across {crm_vai_users} user(s)."
            ),
        }
    )

    if never_count > 0:
        sample = [u["full_name"] for u in never_users[:5]]
        suffix = " and others" if never_count > 5 else ""
        insights.append(
            {
                "type": "warning",
                "theme": "warning",
                "label": "Never Logged In",
                "value": (
                    f"{never_count} provisioned user(s) have never logged in: "
                    f"{', '.join(sample)}{suffix}."
                ),
            }
        )

    return insights


def _section_core_metrics(
    avg_dau: int, active_count: int, all_time_count: int, never_count: int
) -> dict:
    return {
        "id": "core_metrics",
        "title": "Core Metrics",
        "subtitle": "Primary usage indicators for the reporting period",
        "layout": {"rows": 1, "columns": 1},
        "blocks": [
            {
                "type": "kpi_cards",
                "layout": {"rows": 1, "columns": 4},
                "data": [
                    {
                        "title": "Avg. Daily Active Users",
                        "value": avg_dau,
                        "value_type": "number",
                        "subtitle": "Average users active per day this period",
                    },
                    {
                        "title": "Active Users This Period",
                        "value": active_count,
                        "value_type": "number",
                        "subtitle": "Users active during the reporting period",
                    },
                    {
                        "title": "Total Active Users (All Time)",
                        "value": all_time_count,
                        "value_type": "number",
                        "subtitle": "Unique users with at least one session",
                    },
                    {
                        "title": "Never Logged In",
                        "value": never_count,
                        "value_type": "number",
                        "subtitle": "Provisioned users with no login activity",
                        "accent_bar": "#f43f5e",
                        "accent_title": "#9f1239",
                    },
                ],
            }
        ],
    }


def _section_usage_snapshot(
    pre_count: int, post_count: int, crm_vai_sessions: int, crm_direct_total: int
) -> dict:
    return {
        "id": "usage_adoption_snapshot",
        "title": "Usage Adoption Snapshot",
        "subtitle": "Pre-call, post-call and CRM usage this period",
        "layout": {"rows": 1, "columns": 4},
        "blocks": [
            {
                "title": "Pre-Call Users",
                "subtitle": "Users with pre-call sessions this period",
                "value": pre_count,
                "value_type": "number",
                "benchmark": {
                    "change_percentage": 0,
                    "benchmark_value": "previous_week",
                },
            },
            {
                "title": "Post-Call Users",
                "subtitle": "Users with post-call sessions this period",
                "value": post_count,
                "value_type": "number",
                "benchmark": {
                    "change_percentage": 0,
                    "benchmark_value": "previous_week",
                },
            },
            {
                "title": "CRM Activity via VAI",
                "subtitle": "Sessions logged through VAI this period",
                "value": crm_vai_sessions,
                "value_type": "number",
                "benchmark": {
                    "change_percentage": 0,
                    "benchmark_value": "previous_week",
                },
            },
            {
                "title": "CRM Direct Log Interactions",
                "subtitle": "CRM interactions logged directly without VAI",
                "value": crm_direct_total,
                "value_type": "number",
                "benchmark": {
                    "change_percentage": 0,
                    "benchmark_value": "previous_week",
                },
            },
        ],
    }


def _section_regional_chart(regions: list) -> dict:
    return {
        "id": "charts_primary",
        "title": "Regional Adoption",
        "subtitle": "Active users vs. total users by region",
        "layout": {"rows": 1, "columns": 1},
        "blocks": [
            {
                "type": "chart",
                "title": "Regional Adoption",
                "subtitle": "Active users versus total users by region",
                "preferred_visual": "bar_chart",
                "chart_config": {"direction": "horizontal"},
                "layout": {"rows": 1, "columns": 1},
                "data": [
                    {
                        "label": r["region"],
                        "active": r["active_tams"],
                        "total": r["total_tams"],
                        "percentage": round(r["adoption_rate"] * 100, 1),
                    }
                    for r in regions
                ],
            }
        ],
    }


def _section_active_and_never(active_users: list, never_users: list) -> dict:
    return {
        "id": "tables_active_and_never",
        "title": "Active Users & Never Logged In",
        "subtitle": "Users active this period and provisioned users with no activity",
        "table_pair_row_height": "min(42vh, 28rem)",
        "layout": {"rows": 1, "columns": 2},
        "blocks": [
            {
                "type": "table",
                "title": "Active Users This Period",
                "subtitle": f"{len(active_users)} active users",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name"],
                "data": [{"full_name": u["full_name"]} for u in active_users],
            },
            {
                "type": "table",
                "title": "Never Logged In Users",
                "subtitle": "Provisioned users with no login activity",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name"],
                "data": [{"full_name": u["full_name"]} for u in never_users],
            },
        ],
    }


def _section_all_time_users(users: list, count: int) -> dict:
    return {
        "id": "all_time_active_users",
        "title": "Total Active Users (All Time)",
        "subtitle": f"All {count} users with at least one session, ranked by session count",
        "layout": {"rows": 1, "columns": 1},
        "blocks": [
            {
                "type": "table",
                "title": "All-Time Active Users",
                "subtitle": "Ranked by total sessions",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "sessions"],
                "data": [
                    {"full_name": u["full_name"], "sessions": u.get("session_count", 0)}
                    for u in users
                ],
            }
        ],
    }


def _section_pre_post_call(
    pre_users: list, pre_count: int, post_users: list, post_count: int
) -> dict:
    return {
        "id": "pre_post_call_usage",
        "title": "Pre-Call & Post-Call Usage",
        "subtitle": "Users who used Harness before or after calls this period",
        "table_pair_row_height": "min(42vh, 28rem)",
        "layout": {"rows": 1, "columns": 2},
        "blocks": [
            {
                "type": "table",
                "title": "Pre-Call Usage",
                "subtitle": f"{pre_count} users · sessions and active days",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "sessions", "days"],
                "data": [
                    {
                        "full_name": u["full_name"],
                        "sessions": u.get("pre_call_count", 0),
                        "days": u.get("active_pre_call_days", 0),
                    }
                    for u in pre_users
                ],
            },
            {
                "type": "table",
                "title": "Post-Call Usage",
                "subtitle": f"{post_count} users · sessions and active days",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "sessions", "days"],
                "data": [
                    {
                        "full_name": u["full_name"],
                        "sessions": u.get("post_call_count", 0),
                        "days": u.get("active_post_call_days", 0),
                    }
                    for u in post_users
                ],
            },
        ],
    }


def _section_crm_activity(
    crm_vai_users: list,
    crm_vai_sessions: int,
    crm_direct_users: list,
    crm_direct_total: int,
) -> dict:
    return {
        "id": "crm_activity",
        "title": "CRM Activity",
        "subtitle": "CRM interactions logged through VAI and directly",
        "table_pair_row_height": "min(42vh, 28rem)",
        "layout": {"rows": 1, "columns": 2},
        "blocks": [
            {
                "type": "table",
                "title": "CRM Activity Through VAI",
                "subtitle": f"{len(crm_vai_users)} users · {crm_vai_sessions} total sessions",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "sessions"],
                "data": [
                    {"full_name": u["full_name"], "sessions": u.get("session_count", 0)}
                    for u in crm_vai_users
                ],
            },
            {
                "type": "table",
                "title": "CRM Direct Logs Without VAI",
                "subtitle": f"{crm_direct_total} total interactions",
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "interactions"],
                "data": [
                    {
                        "full_name": u["full_name"],
                        "interactions": u.get("direct_log_count", 0),
                    }
                    for u in crm_direct_users
                ],
            },
        ],
    }


def _sections_regional_detail(regions: list) -> list:
    sections = []
    for i in range(0, len(regions), 2):
        pair = regions[i : i + 2]
        blocks = [
            {
                "type": "table",
                "title": f"{r['region']} Region Users",
                "subtitle": (
                    f"{r['active_tams']} of {r['total_tams']} users active "
                    f"· {round(r['adoption_rate'] * 100, 1)}% adoption"
                ),
                "layout": {"rows": 1, "columns": 1},
                "columns": ["full_name", "ecosystem_name", "status"],
                "data": [
                    {
                        "full_name": u["full_name"],
                        "ecosystem_name": u.get("ecosystem_name", ""),
                        "status": "Active" if u.get("active") else "Inactive",
                    }
                    for u in r.get("users", [])
                ],
            }
            for r in pair
        ]
        region_names = " & ".join(r["region"] for r in pair)
        sections.append(
            {
                "id": f"regional_detail_{i // 2}",
                "title": f"Regional Detail — {region_names}",
                "subtitle": "Regional roster with active status",
                "table_pair_row_height": "min(42vh, 28rem)",
                "layout": {"rows": 1, "columns": len(pair)},
                "blocks": blocks,
            }
        )
    return sections


def _build_sections(
    *,
    active_week: dict,
    avg_dau: int,
    all_time: dict,
    never_in: dict,
    pre_call: dict,
    post_call: dict,
    crm_vai: dict,
    crm_direct: dict,
    regional: dict,
) -> list:
    return [
        _section_core_metrics(
            avg_dau,
            active_week.get("count", 0),
            all_time.get("count", 0),
            never_in.get("count", 0),
        ),
        _section_usage_snapshot(
            pre_call.get("count", 0),
            post_call.get("count", 0),
            crm_vai.get("count", 0),
            crm_direct.get("count", 0),
        ),
        _section_regional_chart(regional.get("regions", [])),
        _section_active_and_never(
            active_week.get("users", []),
            never_in.get("users", []),
        ),
        _section_all_time_users(all_time.get("users", []), all_time.get("count", 0)),
        _section_pre_post_call(
            pre_call.get("users", []),
            pre_call.get("count", 0),
            post_call.get("users", []),
            post_call.get("count", 0),
        ),
        _section_crm_activity(
            crm_vai.get("users", []),
            crm_vai.get("count", 0),
            crm_direct.get("users", []),
            crm_direct.get("count", 0),
        ),
        *_sections_regional_detail(regional.get("regions", [])),
    ]


def build_analytics_dashboard(
    start_date: date,
    end_date: date,
    metrics: dict,
    persona: str = "tam",
) -> dict:
    active_week = metrics.get("active_users_this_week", {})
    avg_dau = metrics.get("avg_daily_active_users", 0)
    all_time = metrics.get("total_active_users_all_time", {})
    never_in = metrics.get("never_logged_in_users", {})
    pre_call = metrics.get("pre_call_usage_this_week", {})
    post_call = metrics.get("post_call_usage_this_week", {})
    crm_vai = metrics.get("crm_vai_activity", {})
    crm_direct = metrics.get("crm_direct_logs_this_week", {})
    regional = metrics.get("regional_adoption", {})

    active_count = active_week.get("count", 0)
    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()
    normalized_persona = _normalize_persona(persona)
    persona_label = _persona_label(persona)

    return {
        "page_text": {
            "title": "Harness Analytics",
            "subtitle": "Executive Summary",
            "filters_heading": "Filters",
            "table_empty_message": "No rows in this table for the current filters.",
            "header_meta": [
                {"label": "Start Date", "value": _fmt_date(start_date)},
                {"label": "Data As Of", "value": _fmt_date(end_date)},
                {"label": "Persona", "value": persona_label},
            ],
        },
        "metric_group": "harness_unified_analytics",
        "metric_title": "Harness Analytics",
        "metric_subtitle": "Executive Summary",
        "ui_defaults": _UI_DEFAULTS,
        "tabs": [{"id": "exec", "label": "Executive Summary"}],
        "filters": [
            {
                "name": "date_range",
                "label": "Reporting period",
                "type": "date_range",
                "widget": "date_range",
                "timezone_display": "ET",
                "range_start_label": "START DATE (ET)",
                "range_end_label": "END DATE (ET)",
                "resettable": True,
                "status_text": (
                    f"Showing {active_count} active users for {persona_label} "
                    f"from {start_iso} to {end_iso} (ET)"
                ),
                "default": {"start": start_iso, "end": end_iso},
            }
        ],
        "insights": _build_insights(
            active_count=active_count,
            avg_dau=avg_dau,
            pre_count=pre_call.get("count", 0),
            pre_users=pre_call.get("users", []),
            post_count=post_call.get("count", 0),
            crm_vai_sessions=crm_vai.get("count", 0),
            crm_vai_users=len(crm_vai.get("users", [])),
            never_count=never_in.get("count", 0),
            never_users=never_in.get("users", []),
        ),
        "sections": _build_sections(
            active_week=active_week,
            avg_dau=avg_dau,
            all_time=all_time,
            never_in=never_in,
            pre_call=pre_call,
            post_call=post_call,
            crm_vai=crm_vai,
            crm_direct=crm_direct,
            regional=regional,
        ),
        "metadata": {
            "usage_analytics": {
                "report_start_date": start_iso,
                "report_end_date": end_iso,
                "data_as_of": _fmt_date(end_date),
                "selected_persona": normalized_persona,
                "selected_persona_label": persona_label,
                "source_success": True,
                "source_code": 200,
            }
        },
    }
