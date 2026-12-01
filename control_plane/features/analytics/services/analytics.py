"""``Analytics``: what the rest of Harness may ask this feature to do.

HQ dashboards, user-activity metrics, the activity leaderboard and personal
scorecard, the admin feature-extract (JSON) editor, feature extraction after a
summary edit, and the reads other features use. Each method hands off to the
copied service with the same arguments, so the answers and errors are the old
ones.
"""

from __future__ import annotations

from typing import Any

from control_plane.database.engine import transaction
from control_plane.features.analytics.repositories.feature_extractions import (
    FeatureExtractionRepository,
)
from control_plane.features.analytics.services.dashboard import DashboardService
from control_plane.features.analytics.services.document_refresh_log import (
    get_document_data_refresh_log,
)
from control_plane.features.analytics.services.feature_extract_admin import (
    FeatureExtractService,
)
from control_plane.features.analytics.services.feature_extraction import (
    process_feature_extraction_only,
)
from control_plane.features.analytics.services.metrics import MetricsService
from control_plane.features.analytics.services.metrics_dashboard import (
    build_analytics_dashboard,
)
from control_plane.features.analytics.services.scorecard import ScorecardService


class Analytics:
    # ---------- HQ dashboards and metrics ----------

    async def dashboard_url(self, *args: Any, **kwargs: Any) -> dict:
        return await DashboardService.get_metabase_dashboard_url(*args, **kwargs)

    async def user_activity_metrics(self, *args: Any, **kwargs: Any) -> dict:
        return await MetricsService.get_user_activity_metrics(*args, **kwargs)

    def metrics_dashboard(self, *args: Any, **kwargs: Any) -> dict:
        return build_analytics_dashboard(*args, **kwargs)

    # ---------- scorecard ----------

    async def leaderboard(self, *args: Any, **kwargs: Any) -> dict:
        return await ScorecardService.get_leaderboard(*args, **kwargs)

    async def filter_options(self, *args: Any, **kwargs: Any) -> dict:
        return await ScorecardService.get_filter_options(*args, **kwargs)

    async def personal_metadata(self, *args: Any, **kwargs: Any) -> dict:
        return await ScorecardService.get_personal_metadata(*args, **kwargs)

    async def session_counts_for_user(self, *args: Any, **kwargs: Any) -> dict:
        """One rep's session/run counts in a window (rep dashboard usage)."""
        return await ScorecardService.get_session_counts_for_user(*args, **kwargs)

    # ---------- admin feature-extract (JSON) editor ----------

    async def list_feature_files(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.list_files(*args, **kwargs)

    async def get_feature_file(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.get_file(*args, **kwargs)

    async def validate_feature_file(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.validate_file(*args, **kwargs)

    async def put_feature_file(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.upload_file(*args, **kwargs)

    async def list_feature_backups(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.list_backups(*args, **kwargs)

    async def get_feature_backup(self, *args: Any, **kwargs: Any) -> Any:
        return await FeatureExtractService.get_backup(*args, **kwargs)

    # ---------- feature extraction ----------

    async def process_feature_extraction_only(
        self, session_id: str, tenant_id: str
    ) -> None:
        """Re-run feature extraction after a summary edit (the end-of-call
        queue's ``feature_extraction_only`` message)."""
        await process_feature_extraction_only(session_id, tenant_id)

    @staticmethod
    def feature_extraction_exists(session_id: str) -> bool:
        """Whether a feature extraction row exists for the session (old
        ``post_call_feature_extraction_repository.exists_for_session``)."""
        with transaction() as db:
            return FeatureExtractionRepository(db).exists_for_session(session_id)

    @staticmethod
    def document_refresh_logs(doc_ids: list[str]) -> dict:
        """The latest refresh of each dataset/document before now (``doc_id``
        -> ``{"refreshTimestamp", "lastCheckTimestamp"}`` or None)."""
        return get_document_data_refresh_log(doc_ids)


__all__ = ["Analytics"]
