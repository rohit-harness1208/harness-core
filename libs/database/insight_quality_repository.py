"""
Insight-quality score repository.

Reads/writes rows in the ``insight_quality_scores`` table.  Rows are
tenant-scoped (FK to ``tenants.id``); the repo resolves tenant UUIDs from
``tenant_name`` so callers only pass the human-readable tenant identifier
(e.g. ``"clienta"``).

Async reads (``get_scores_async``) power the /analytics/clienta/metrics/v2/
endpoint.  Sync ``upsert_scores`` is used by
``scripts/seed_insight_quality_scores.py``.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterable, Sequence

from sqlalchemy import select
from sqlalchemy import text as sa_text

from libs.database.sync_models import InsightQualityScore, Tenant
from libs.database.sync_session import AsyncSessionLocal, SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


_SCORE_COLUMNS = (
    InsightQualityScore.session_id,
    InsightQualityScore.score,
    InsightQualityScore.insight_level,
    InsightQualityScore.facts_quantifiable,
    InsightQualityScore.customer_cues,
    InsightQualityScore.strategy,
    InsightQualityScore.actionability,
    InsightQualityScore.source,
    InsightQualityScore.feedback,
    InsightQualityScore.recorded_at,
)


async def _resolve_tenant_id_async(tenant_name: str) -> uuid.UUID | None:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Tenant.id).where(Tenant.tenant_name == tenant_name)
        )
        return result.scalar_one_or_none()


def _resolve_tenant_id_sync(tenant_name: str, session_factory=None) -> uuid.UUID | None:
    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        row = db.execute(
            select(Tenant.id).where(Tenant.tenant_name == tenant_name)
        ).scalar_one_or_none()
        return row
    finally:
        db.close()


async def get_scores_async(
    tenant_name: str,
    session_ids: Sequence[str] | None = None,
) -> Sequence[Any]:
    """Return insight-quality score rows for the given tenant.

    Args:
        tenant_name: Tenant key (e.g. ``"clienta"``).
        session_ids: Optional subset of session ids to fetch.  When empty or
            ``None`` returns every score row for the tenant.

    Returns ``Row`` objects with the columns listed in ``_SCORE_COLUMNS``.
    Returns an empty list if the tenant is unknown or no sessions match.
    """
    tenant_id = await _resolve_tenant_id_async(tenant_name)
    if tenant_id is None:
        return []

    if session_ids is not None and not session_ids:
        return []

    query = select(*_SCORE_COLUMNS).where(InsightQualityScore.tenant_id == tenant_id)
    if session_ids is not None:
        query = query.where(InsightQualityScore.session_id.in_(list(session_ids)))

    async with AsyncSessionLocal() as session:
        result = await session.execute(query)
        return result.all()


def upsert_scores(
    tenant_name: str,
    rows: Iterable[dict],
    session_factory=None,
) -> int:
    """Bulk upsert insight-quality score rows for a tenant.

    Each input dict must carry at least:
      ``session_id``, ``score``, ``insight_level``, ``facts_quantifiable``,
      ``customer_cues``, ``strategy``, ``actionability``, ``source``.
    Optional: ``feedback``, ``recorded_at``.

    On conflict (``session_id`` PK) every column is refreshed — this is what
    lets the LLM pass overwrite the heuristic pass when the seed script runs
    the ratings JSON after the scores JSON.

    Returns the number of rows upserted.
    """
    tenant_id = _resolve_tenant_id_sync(tenant_name, session_factory=session_factory)
    if tenant_id is None:
        raise ValueError(f"Unknown tenant_name={tenant_name!r}; aborting upsert.")

    payload: list[dict] = []
    for row in rows:
        session_id = row.get("session_id")
        if not session_id:
            continue
        payload.append(
            {
                "session_id": session_id,
                "tenant_id": str(tenant_id),
                "score": int(row["score"]),
                "insight_level": row["insight_level"],
                "facts_quantifiable": bool(row.get("facts_quantifiable", False)),
                "customer_cues": bool(row.get("customer_cues", False)),
                "strategy": bool(row.get("strategy", False)),
                "actionability": bool(row.get("actionability", False)),
                "source": row.get("source", "heuristic"),
                "feedback": row.get("feedback"),
                "recorded_at": row.get("recorded_at"),
            }
        )

    if not payload:
        return 0

    # Use raw SQL to avoid SQLAlchemy Base mixin injecting `id`/`created_at`/
    # `updated_at` columns that do not exist in this table's DDL.
    raw_sql = """
        INSERT INTO insight_quality_scores
            (session_id, tenant_id, score, insight_level, facts_quantifiable,
             customer_cues, strategy, actionability, source, feedback, recorded_at)
        VALUES
            (:session_id, CAST(:tenant_id AS UUID), :score, :insight_level,
             :facts_quantifiable, :customer_cues, :strategy, :actionability,
             :source, :feedback, :recorded_at)
        ON CONFLICT (session_id) DO UPDATE SET
            tenant_id         = EXCLUDED.tenant_id,
            score             = EXCLUDED.score,
            insight_level     = EXCLUDED.insight_level,
            facts_quantifiable = EXCLUDED.facts_quantifiable,
            customer_cues     = EXCLUDED.customer_cues,
            strategy          = EXCLUDED.strategy,
            actionability     = EXCLUDED.actionability,
            source            = EXCLUDED.source,
            feedback          = EXCLUDED.feedback,
            recorded_at       = EXCLUDED.recorded_at
    """

    factory = session_factory or SyncSessionLocal
    db = factory()
    try:
        db.execute(sa_text(raw_sql), payload)
        db.commit()
        logger.info(
            "Upserted %d insight_quality_scores rows for tenant=%s",
            len(payload),
            tenant_name,
        )
        return len(payload)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
