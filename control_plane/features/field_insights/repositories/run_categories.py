"""Peer aggregates over ``run_categories`` (the rep dashboard's "What My Peers
Are Asking" section).

Copied from the two query helpers in ``rep_dashboard/services/peers_service.py``
(``_category_counts`` and ``_distinct_run_count``), which built SQLAlchemy
queries inside the service. Same SQL. ``run_categories`` belongs to analytics,
so it is read through a lightweight ``table()`` stand-in for the columns used
here (only the owner's repositories may import its model).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from sqlalchemy import column as sa_column
from sqlalchemy import distinct, func, select
from sqlalchemy import table as sa_table
from sqlalchemy.ext.asyncio import AsyncSession

_RUN_CATEGORIES = sa_table(
    "run_categories",
    sa_column("run_id"),
    sa_column("category"),
    sa_column("category_type"),
    sa_column("persona"),
    sa_column("run_type"),
    sa_column("run_created_at"),
)


class RunCategoryCountsRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def category_counts(
        self,
        *,
        persona: str,
        run_types: Iterable[str],
        category_type: str,
        start,
        end=None,
        limit: Optional[int] = None,
    ) -> list[tuple[str, int]]:
        """Distinct-run counts per category in ``[start, end)``, count desc."""
        rc = _RUN_CATEGORIES.c
        n = func.count(distinct(rc.run_id))
        q = (
            select(rc.category, n.label("n"))
            .where(
                rc.persona == persona,
                rc.run_type.in_(run_types),
                rc.category_type == category_type,
                rc.run_created_at >= start,
            )
            .group_by(rc.category)
            .order_by(n.desc())
        )
        if end is not None:
            q = q.where(rc.run_created_at < end)
        if limit is not None:
            q = q.limit(limit)
        rows = (await self._session.execute(q)).all()
        return [(category, int(count)) for category, count in rows]

    async def distinct_run_count(
        self, *, persona: str, run_types: Iterable[str], start
    ) -> int:
        """Distinct runs for ``persona`` since ``start``."""
        rc = _RUN_CATEGORIES.c
        q = select(func.count(distinct(rc.run_id))).where(
            rc.persona == persona,
            rc.run_type.in_(run_types),
            rc.run_created_at >= start,
        )
        return int((await self._session.execute(q)).scalar() or 0)
