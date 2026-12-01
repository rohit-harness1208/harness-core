"""HQ user-activity metrics (``/analytics/metrics``).

Copied from ``analytics/dashboard/metrics_service.py``. Changes: the usage
queries run through ``UsageRepository`` (the copy of the usage half of
``libs/database/user_repository.py``) in one ``async_transaction()`` each, as
each old function opened its own session; ``get_users_by_persona_async`` is
auth's recorded copy (``UserRepository``), also one transaction per call. The
module-level names are the old ones, so the logic below is unchanged. The
client user seeder and the CRM S3 reader are still the old code (phase 10).
"""

import asyncio
import logging
from datetime import date, datetime
from functools import partial

from libs.commons.utils.date_window import utc_day_window
from libs.integrations.crm_s3_reader import read_crm_direct_logs

from control_plane.auth.repositories.users import UserRepository
from control_plane.database.engine import async_transaction
from control_plane.features.analytics.repositories.usage import UsageRepository
from control_plane.tenancy import client_user_directory

logger = logging.getLogger(__name__)


def _usage(name: str):
    """The old ``libs.database.user_repository`` function ``name``, one
    transaction per call."""

    async def call(*args, **kwargs):
        async with async_transaction() as db:
            return await getattr(UsageRepository(db), name)(*args, **kwargs)

    call.__name__ = name
    return call


get_active_users_async = _usage("get_active_users_async")
get_avg_daily_active_users_async = _usage("get_avg_daily_active_users_async")
get_crm_drafted_sessions_async = _usage("get_crm_drafted_sessions_async")
get_daily_active_users_async = _usage("get_daily_active_users_async")
get_never_logged_in_users_async = _usage("get_never_logged_in_users_async")
get_post_call_usage_async = _usage("get_post_call_usage_async")
get_pre_call_usage_async = _usage("get_pre_call_usage_async")
get_user_metrics_aggregated_async = _usage("get_user_metrics_aggregated_async")
get_users_with_runs_async = _usage("get_users_with_runs_async")


async def get_users_by_persona_async(
    tenant_id_str: str, persona: str, status: str = "active"
) -> list[dict]:
    """Users of a persona in the tenant (auth's copy of the old function)."""
    async with async_transaction() as db:
        return await UserRepository(db).get_users_by_persona_async(
            tenant_id_str, persona, status
        )


REGION_ECOSYSTEM_MAP = {
    "Northeast": {"E01", "E15", "E26", "E28", "E30"},
    "Midwest": {"E03", "E04", "E12", "E19", "E21", "E24", "E27", "E32"},
    "South": {"E02", "E05", "E09", "E18", "E23", "E29", "E33", "E41", "E42", "E43"},
    "West": {"E08", "E10", "E17", "E25", "E31", "E39", "E40"},
}
UNASSIGNED_REGION = "Unassigned"


class MetricsService:
    @staticmethod
    def _normalize_persona(persona: str | None) -> str:
        normalized = (persona or "tam").strip().lower()
        return normalized or "tam"

    @staticmethod
    def _normalize_string_list(value: object) -> list[str]:
        if value is None:
            return []
        values = value if isinstance(value, (list, tuple, set)) else [value]
        normalized_values: list[str] = []
        seen: set[str] = set()
        for item in values:
            normalized = str(item or "").strip()
            if not normalized:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            normalized_values.append(normalized)
        return normalized_values

    @staticmethod
    def _format_ecosystem_names_for_codes(user: dict, codes: list[str]) -> str:
        """Map region ecosystem codes to display names; fall back to code."""
        raw_codes = user.get("ecosystem_codes") or user.get("ecosystem_code")
        raw_names = user.get("ecosystem_names") or user.get("ecosystem_name")
        code_list = (
            list(raw_codes)
            if isinstance(raw_codes, (list, tuple))
            else ([raw_codes] if raw_codes else [])
        )
        name_list = (
            list(raw_names)
            if isinstance(raw_names, (list, tuple))
            else ([raw_names] if raw_names else [])
        )
        code_to_name: dict[str, str] = {}
        for i, code in enumerate(code_list):
            code_key = str(code or "").strip().upper()
            if not code_key or i >= len(name_list):
                continue
            name = str(name_list[i] or "").strip()
            if name:
                code_to_name[code_key] = name

        labels = [code_to_name.get(code.upper(), code) for code in codes if code]
        if labels:
            return ", ".join(labels)

        return ", ".join(
            MetricsService._normalize_string_list(
                user.get("ecosystem_names") or user.get("ecosystem_name")
            )
        )

    @staticmethod
    def _build_user_index(all_user_data: dict | None) -> dict[str, dict]:
        """Re-key bulk-loaded user data by normalized provider_user_id.

        `get_all_user_data()` keys entries by "tenant:provider_id" with the
        original casing; enrichment looks users up case-insensitively, so we
        index on the lower-cased provider_user_id carried in each value.
        """
        index: dict[str, dict] = {}
        for value in (all_user_data or {}).values():
            if not isinstance(value, dict):
                continue
            normalized = str(value.get("provider_user_id") or "").strip().lower()
            if normalized and normalized not in index:
                index[normalized] = value
        return index

    @staticmethod
    def _resolve_user_data(
        seeder,
        user_index: dict | None,
        resolve_cache: dict | None,
        tenant_name: str,
        provider_user_id: str,
    ) -> dict:
        """Resolve a single user's data with request-scoped memoization.

        Order: in-request memo -> bulk index -> single per-user DB lookup
        (memoized, including negative results). This collapses the per-user,
        per-section query fan-out into at most one query per unique user.
        """
        raw_provider_user_id = str(provider_user_id or "").strip()
        normalized_provider_user_id = raw_provider_user_id.lower()
        if not raw_provider_user_id:
            return {}
        if resolve_cache is not None and normalized_provider_user_id in resolve_cache:
            return resolve_cache[normalized_provider_user_id]

        user_data: dict = {}
        if user_index:
            user_data = user_index.get(normalized_provider_user_id) or {}

        if not user_data:
            lookup_candidates = [raw_provider_user_id]
            if (
                normalized_provider_user_id
                and normalized_provider_user_id != raw_provider_user_id
            ):
                lookup_candidates.append(normalized_provider_user_id)
            for candidate in lookup_candidates:
                user_data = seeder.get_user_data(tenant_name, candidate) or {}
                if user_data:
                    break

        if resolve_cache is not None:
            resolve_cache[normalized_provider_user_id] = user_data
        return user_data

    @staticmethod
    def _build_user_context(
        seeder,
        tenant_name: str,
        provider_user_id: str,
        user: dict | None = None,
        user_index: dict | None = None,
        resolve_cache: dict | None = None,
    ) -> dict:
        normalized_provider_user_id = str(provider_user_id or "").strip().lower()
        raw_provider_user_id = str(provider_user_id or "").strip()

        user_data = MetricsService._resolve_user_data(
            seeder,
            user_index,
            resolve_cache,
            tenant_name,
            provider_user_id,
        )

        first = user_data.get("first_name") or (user or {}).get("first_name") or ""
        last = user_data.get("last_name") or (user or {}).get("last_name") or ""
        full_name = (
            f"{first} {last}".strip()
            or raw_provider_user_id
            or normalized_provider_user_id
        )
        ecosystem_codes = MetricsService._normalize_string_list(
            user_data.get("ecosystem_codes")
            or user_data.get("ecosystem_code")
            or user_data.get("team_codes")
            or user_data.get("team_code")
            or (user or {}).get("ecosystem_codes")
            or (user or {}).get("ecosystem_code")
        )
        ecosystem_names = MetricsService._normalize_string_list(
            user_data.get("ecosystem_names")
            or user_data.get("ecosystem_name")
            or (user or {}).get("ecosystem_names")
            or (user or {}).get("ecosystem_name")
        )
        ecosystem_code = ecosystem_codes[0] if ecosystem_codes else ""
        ecosystem_name = ecosystem_names[0] if ecosystem_names else ""
        return {
            "provider_user_id": raw_provider_user_id or normalized_provider_user_id,
            "full_name": full_name,
            "userId": user_data.get("userId"),
            "ecosystem_code": str(ecosystem_code or "").strip(),
            "ecosystem_codes": ecosystem_codes,
            "ecosystem_name": str(ecosystem_name or "").strip(),
            "ecosystem_names": ecosystem_names,
        }

    @staticmethod
    def _get_date_window(
        start_date: date,
        end_date: date,
    ) -> tuple[datetime, datetime, int]:
        return utc_day_window(start_date, end_date)

    @staticmethod
    def _enrich_user(
        seeder,
        tenant_name: str,
        provider_user_id: str,
        user_index: dict | None = None,
        resolve_cache: dict | None = None,
    ) -> dict:
        user_context = MetricsService._build_user_context(
            seeder,
            tenant_name,
            provider_user_id,
            user_index=user_index,
            resolve_cache=resolve_cache,
        )
        return {
            "provider_user_id": user_context["provider_user_id"],
            "full_name": user_context["full_name"],
        }

    @staticmethod
    async def _get_active_persona_roster(
        tenant_name: str,
        seeder,
        persona: str,
        user_index: dict | None = None,
        resolve_cache: dict | None = None,
    ) -> list[dict]:
        normalized_persona = MetricsService._normalize_persona(persona)
        users = await get_users_by_persona_async(
            tenant_name,
            persona=normalized_persona,
            status="active",
        )
        roster = []
        seen_provider_ids = set()
        for user in users:
            provider_user_id = str(user.get("provider_user_id") or "").strip()
            normalized_provider_user_id = provider_user_id.lower()
            if (
                not normalized_provider_user_id
                or normalized_provider_user_id in seen_provider_ids
            ):
                continue
            seen_provider_ids.add(normalized_provider_user_id)
            user_context = MetricsService._build_user_context(
                seeder,
                tenant_name,
                provider_user_id,
                user=user,
                user_index=user_index,
                resolve_cache=resolve_cache,
            )
            roster.append(
                {
                    **user_context,
                    "provider_user_id_normalized": normalized_provider_user_id,
                }
            )
        return roster

    @staticmethod
    def _get_cognito_subs(active_roster: list[dict]) -> set[str]:
        return {entry["userId"] for entry in active_roster if entry.get("userId")}

    @staticmethod
    async def _get_active_users_this_week(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        persona: str,
    ) -> dict:
        rows = await get_active_users_async(
            tenant_name,
            cognito_subs,
            persona=persona,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        users = [
            MetricsService._enrich_user(seeder, r.tenant_name, r.provider_user_id)
            for r in rows
        ]
        return {"active_users_this_week": {"count": len(users), "users": users}}

    @staticmethod
    async def _get_avg_daily_active_users(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        day_count: int,
        persona: str,
    ) -> dict:
        rows = await get_avg_daily_active_users_async(
            tenant_name,
            cognito_subs,
            persona=persona,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        total = sum(r.user_count for r in rows)
        avg = int(round(total / day_count)) if day_count > 0 else 0
        return {"avg_daily_active_users": avg}

    @staticmethod
    async def _get_total_active_users_all_time(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        persona: str,
    ) -> dict:
        rows = await get_active_users_async(
            tenant_name,
            cognito_subs,
            persona=persona,
            include_session_count=True,
        )
        users = [
            {
                **MetricsService._enrich_user(
                    seeder, r.tenant_name, r.provider_user_id
                ),
                "session_count": r.session_count,
            }
            for r in rows
        ]
        return {"total_active_users_all_time": {"count": len(users), "users": users}}

    @staticmethod
    async def _get_never_logged_in_users(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        persona: str,
    ) -> dict:
        rows = await get_never_logged_in_users_async(
            tenant_name,
            persona=persona,
            cognito_subs=cognito_subs,
        )
        users = [
            MetricsService._enrich_user(seeder, r.tenant_name, r.provider_user_id)
            for r in rows
        ]
        return {"never_logged_in_users": {"count": len(users), "users": users}}

    @staticmethod
    async def _get_pre_call_usage(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        persona: str,
    ) -> dict:
        rows = await get_pre_call_usage_async(
            tenant_name,
            cognito_subs,
            persona=persona,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        users = [
            {
                **MetricsService._enrich_user(
                    seeder, r.tenant_name, r.provider_user_id
                ),
                "pre_call_count": r.pre_call_count,
                "active_pre_call_days": r.active_pre_call_days,
            }
            for r in rows
        ]
        return {"pre_call_usage_this_week": {"count": len(users), "users": users}}

    @staticmethod
    async def _get_post_call_usage(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        persona: str,
    ) -> dict:
        rows = await get_post_call_usage_async(
            tenant_name,
            cognito_subs,
            persona=persona,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        users = [
            {
                **MetricsService._enrich_user(
                    seeder, r.tenant_name, r.provider_user_id
                ),
                "post_call_count": r.post_call_count,
                "active_post_call_days": r.active_post_call_days,
            }
            for r in rows
        ]
        return {"post_call_usage_this_week": {"count": len(users), "users": users}}

    @staticmethod
    async def _get_crm_metrics(
        tenant_name: str,
        seeder,
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        persona: str,
    ) -> dict:
        """Compute combined VAI CRM activity from drafted/submitted DB sessions."""
        empty = {
            "crm_vai_activity": {
                "count": 0,
                "users": [],
            },
        }
        try:
            db_rows = await get_crm_drafted_sessions_async(
                tenant_name,
                cognito_subs,
                persona=persona,
                start_dt=start_dt,
                end_dt=end_dt,
            )
            if not db_rows:
                return empty

            session_to_user = {r.session_id: r.provider_user_id for r in db_rows}

            user_metrics: dict[str, dict] = {}

            for uid in session_to_user.values():
                user_metrics.setdefault(
                    uid,
                    {
                        **MetricsService._enrich_user(seeder, tenant_name, uid),
                        "session_count": 0,
                    },
                )
                user_metrics[uid]["session_count"] += 1

            users = list(user_metrics.values())
            users.sort(key=lambda u: u["session_count"], reverse=True)

            return {
                "crm_vai_activity": {
                    "count": len(session_to_user),
                    "users": users,
                },
            }
        except Exception as e:
            logger.error(f"Error computing CRM metrics: {e}", exc_info=True)
            return empty

    @staticmethod
    async def _get_crm_direct_logs(
        active_roster: list[dict],
        start_dt: datetime,
        end_dt: datetime,
    ) -> dict:
        """Users who logged notes directly into CRM without using HARNESS."""
        empty = {"crm_direct_logs_this_week": {"count": 0, "users": []}}
        try:
            if not active_roster:
                return empty
            loop = asyncio.get_running_loop()
            direct_df = await loop.run_in_executor(
                None,
                partial(
                    read_crm_direct_logs,
                    start_dt=start_dt,
                    end_dt=end_dt,
                ),
            )

            if direct_df.empty:
                logger.info(
                    "CRM direct logs: S3 returned empty after date/product filters"
                )
                return empty

            roster_by_id = {
                user["provider_user_id_normalized"]: user
                for user in active_roster
                if user.get("provider_user_id_normalized")
            }
            provider_ids_lower = set(roster_by_id)

            pre_filter_count = len(direct_df)
            direct_df = direct_df[
                direct_df["crm_user_id"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(provider_ids_lower)
            ]

            logger.info(
                "CRM direct logs: %d rows before persona filter, %d after "
                "(provider_ids=%d)",
                pre_filter_count,
                len(direct_df),
                len(provider_ids_lower),
            )

            if direct_df.empty:
                return empty

            total = int(direct_df["direct_log_count"].sum())
            users = []
            for _, row in direct_df.iterrows():
                normalized_id = str(row["crm_user_id"]).strip().lower()
                roster_user = roster_by_id.get(normalized_id, {})
                users.append(
                    {
                        "provider_user_id": roster_user.get(
                            "provider_user_id",
                            normalized_id,
                        ),
                        "full_name": roster_user.get("full_name", normalized_id),
                        "direct_log_count": int(row["direct_log_count"]),
                    }
                )
            users.sort(key=lambda u: u["direct_log_count"], reverse=True)
            return {"crm_direct_logs_this_week": {"count": total, "users": users}}
        except Exception as e:
            logger.error(f"Error computing CRM direct logs: {e}", exc_info=True)
            return empty

    @staticmethod
    async def _get_regional_adoption(
        tenant_name: str,
        active_roster: list[dict],
        cognito_subs: set[str],
        start_dt: datetime,
        end_dt: datetime,
        persona: str,
    ) -> dict:
        """HARNESS adoption broken down by geographic region for the selected range."""
        empty = {"regional_adoption": {"regions": []}}
        try:
            if not active_roster:
                return empty

            # Build reverse lookup: ecosystem_code -> region
            eco_to_region = {}
            for region, codes in REGION_ECOSYSTEM_MAP.items():
                for code in codes:
                    eco_to_region[code] = region

            active_user_ids = set()
            if cognito_subs:
                active_rows = await get_users_with_runs_async(
                    tenant_name,
                    cognito_subs,
                    persona=persona,
                    start_dt=start_dt,
                    end_dt=end_dt,
                )
                active_user_ids = {
                    str(r.provider_user_id).strip().lower()
                    for r in active_rows
                    if getattr(r, "provider_user_id", None)
                }

            # Build per-region data
            region_data: dict[str, list] = {
                region_name: [] for region_name in REGION_ECOSYSTEM_MAP
            }
            region_data[UNASSIGNED_REGION] = []

            for user in active_roster:
                provider_user_id = user.get("provider_user_id", "")
                normalized_provider_user_id = user.get(
                    "provider_user_id_normalized",
                    str(provider_user_id).strip().lower(),
                )
                ecosystem_codes = [
                    code.upper()
                    for code in MetricsService._normalize_string_list(
                        user.get("ecosystem_codes") or user.get("ecosystem_code")
                    )
                ]
                region_codes: dict[str, list[str]] = {}
                for ecosystem_code in ecosystem_codes:
                    region = eco_to_region.get(ecosystem_code)
                    if not region:
                        continue
                    region_codes.setdefault(region, []).append(ecosystem_code)

                if not region_codes:
                    region_codes[UNASSIGNED_REGION] = (
                        ecosystem_codes[:1] if ecosystem_codes else [""]
                    )

                for region, codes in region_codes.items():
                    region_data[region].append(
                        {
                            "provider_user_id": provider_user_id,
                            "full_name": user.get("full_name", provider_user_id),
                            "ecosystem_name": (
                                MetricsService._format_ecosystem_names_for_codes(
                                    user, codes
                                )
                            ),
                            "active": normalized_provider_user_id in active_user_ids,
                        }
                    )

            regions = []
            ordered_regions = list(REGION_ECOSYSTEM_MAP)
            if region_data[UNASSIGNED_REGION]:
                ordered_regions.append(UNASSIGNED_REGION)
            for region_name in ordered_regions:
                users = region_data[region_name]
                total = len(users)
                active = sum(1 for u in users if u["active"])
                regions.append(
                    {
                        "region": region_name,
                        "total_tams": total,
                        "active_tams": active,
                        "adoption_rate": round(active / total, 2) if total > 0 else 0,
                        "users": users,
                    }
                )

            return {"regional_adoption": {"regions": regions}}
        except Exception as e:
            logger.error(f"Error computing regional adoption: {e}", exc_info=True)
            return empty

    @staticmethod
    async def get_user_activity_metrics(
        tenant_name: str,
        start_date: date,
        end_date: date,
        persona: str = "tam",
    ) -> dict:
        normalized_persona = MetricsService._normalize_persona(persona)
        start_dt, end_dt, day_count = MetricsService._get_date_window(
            start_date,
            end_date,
        )
        seeder = client_user_directory(tenant_name)

        # Load the full user directory once per request and index it by
        # normalized provider_user_id. Enrichment resolves from this in-memory
        # index (falling back to a single, memoized per-user query on a miss)
        # instead of issuing one DB query per user per metric section, which
        # caused a severe N+1 on this endpoint.
        try:
            all_user_data = await seeder.get_all_user_data_async()
        except Exception:
            logger.warning(
                "Failed to bulk-load user data for metrics enrichment; "
                "falling back to per-user lookups",
                exc_info=True,
            )
            all_user_data = {}
        user_index = MetricsService._build_user_index(all_user_data)
        resolve_cache: dict[str, dict] = {}

        active_roster = await MetricsService._get_active_persona_roster(
            tenant_name,
            seeder,
            normalized_persona,
            user_index=user_index,
            resolve_cache=resolve_cache,
        )
        cognito_subs = MetricsService._get_cognito_subs(active_roster)

        # Run aggregated DB query, daily active users, and S3 call concurrently
        aggregated_rows, daily_rows, crm_direct = await asyncio.gather(
            get_user_metrics_aggregated_async(
                tenant_name,
                cognito_subs,
                persona=normalized_persona,
                start_dt=start_dt,
                end_dt=end_dt,
            ),
            get_daily_active_users_async(
                tenant_name,
                cognito_subs,
                persona=normalized_persona,
                start_dt=start_dt,
                end_dt=end_dt,
            ),
            MetricsService._get_crm_direct_logs(active_roster, start_dt, end_dt),
        )

        result = MetricsService._reshape_aggregated_metrics(
            aggregated_rows,
            daily_rows,
            day_count,
            seeder,
            tenant_name,
            active_roster,
            user_index=user_index,
            resolve_cache=resolve_cache,
        )
        result.update(crm_direct)
        return result

    @staticmethod
    def _reshape_aggregated_metrics(
        rows: list,
        daily_rows: list,
        day_count: int,
        seeder,
        tenant_name: str,
        active_roster: list[dict],
        user_index: dict | None = None,
        resolve_cache: dict | None = None,
    ) -> dict:
        """Reshape the single aggregated query result into the dict structure
        expected by the dashboard builder."""
        active_users_this_week = []
        total_active_all_time = []
        never_logged_in = []
        pre_call_users = []
        post_call_users = []
        crm_vai_users: dict[str, dict] = {}
        crm_vai_total = 0
        # Same definition as Active Users This Period: non-deleted sessions in range.
        active_user_ids_in_range: set[str] = set()

        for row in rows:
            enriched = MetricsService._enrich_user(
                seeder,
                tenant_name,
                row.provider_user_id,
                user_index=user_index,
                resolve_cache=resolve_cache,
            )

            # Active users this week (any non-deleted session in range)
            if row.range_session_count > 0:
                active_users_this_week.append(enriched)
                active_user_ids_in_range.add(str(row.provider_user_id).strip().lower())

            # All-time active (any non-deleted session ever)
            if row.total_session_count > 0:
                total_active_all_time.append(
                    {
                        **enriched,
                        "session_count": row.total_session_count,
                    }
                )

            # Never logged in (zero non-deleted sessions ever)
            if row.total_session_count == 0:
                never_logged_in.append(enriched)

            # Pre-call usage
            if row.pre_call_count > 0:
                pre_call_users.append(
                    {
                        **enriched,
                        "pre_call_count": row.pre_call_count,
                        "active_pre_call_days": row.active_pre_call_days,
                    }
                )

            # Post-call usage
            if row.post_call_count > 0:
                post_call_users.append(
                    {
                        **enriched,
                        "post_call_count": row.post_call_count,
                        "active_post_call_days": row.active_post_call_days,
                    }
                )

            # CRM VAI
            if row.crm_vai_count > 0:
                crm_vai_total += row.crm_vai_count
                crm_vai_users[row.provider_user_id] = {
                    **enriched,
                    "session_count": row.crm_vai_count,
                }

        # Sort lists to match original behavior
        total_active_all_time.sort(key=lambda u: u["session_count"], reverse=True)
        pre_call_users.sort(key=lambda u: u["pre_call_count"], reverse=True)
        post_call_users.sort(key=lambda u: u["post_call_count"], reverse=True)
        crm_vai_list = sorted(
            crm_vai_users.values(), key=lambda u: u["session_count"], reverse=True
        )

        # Avg daily active users
        total_daily = sum(r.user_count for r in daily_rows)
        avg_daily = int(round(total_daily / day_count)) if day_count > 0 else 0

        # Regional adoption: same active set as Active Users This Period
        regional = MetricsService._build_regional_adoption(
            active_roster,
            active_user_ids_in_range,
        )

        return {
            "active_users_this_week": {
                "count": len(active_users_this_week),
                "users": active_users_this_week,
            },
            "avg_daily_active_users": avg_daily,
            "total_active_users_all_time": {
                "count": len(total_active_all_time),
                "users": total_active_all_time,
            },
            "never_logged_in_users": {
                "count": len(never_logged_in),
                "users": never_logged_in,
            },
            "pre_call_usage_this_week": {
                "count": len(pre_call_users),
                "users": pre_call_users,
            },
            "post_call_usage_this_week": {
                "count": len(post_call_users),
                "users": post_call_users,
            },
            "crm_vai_activity": {
                "count": crm_vai_total,
                "users": crm_vai_list,
            },
            "regional_adoption": regional,
        }

    @staticmethod
    def _build_regional_adoption(
        active_roster: list[dict],
        active_user_ids: set[str],
    ) -> dict:
        """Build regional adoption data from roster and active user IDs."""
        eco_to_region = {}
        for region, codes in REGION_ECOSYSTEM_MAP.items():
            for code in codes:
                eco_to_region[code] = region

        region_data: dict[str, list] = {
            region_name: [] for region_name in REGION_ECOSYSTEM_MAP
        }
        region_data[UNASSIGNED_REGION] = []

        for user in active_roster:
            provider_user_id = user.get("provider_user_id", "")
            normalized_provider_user_id = user.get(
                "provider_user_id_normalized",
                str(provider_user_id).strip().lower(),
            )
            ecosystem_codes = [
                code.upper()
                for code in MetricsService._normalize_string_list(
                    user.get("ecosystem_codes") or user.get("ecosystem_code")
                )
            ]
            region_codes: dict[str, list[str]] = {}
            for ecosystem_code in ecosystem_codes:
                region = eco_to_region.get(ecosystem_code)
                if not region:
                    continue
                region_codes.setdefault(region, []).append(ecosystem_code)

            if not region_codes:
                region_codes[UNASSIGNED_REGION] = (
                    ecosystem_codes[:1] if ecosystem_codes else [""]
                )

            for region, codes in region_codes.items():
                region_data[region].append(
                    {
                        "provider_user_id": provider_user_id,
                        "full_name": user.get("full_name", provider_user_id),
                        "ecosystem_name": (
                            MetricsService._format_ecosystem_names_for_codes(
                                user, codes
                            )
                        ),
                        "active": normalized_provider_user_id in active_user_ids,
                    }
                )

        regions = []
        ordered_regions = list(REGION_ECOSYSTEM_MAP)
        if region_data[UNASSIGNED_REGION]:
            ordered_regions.append(UNASSIGNED_REGION)
        for region_name in ordered_regions:
            users = region_data[region_name]
            total = len(users)
            active = sum(1 for u in users if u["active"])
            regions.append(
                {
                    "region": region_name,
                    "total_tams": total,
                    "active_tams": active,
                    "adoption_rate": round(active / total, 2) if total > 0 else 0,
                    "users": users,
                }
            )

        return {"regions": regions}
