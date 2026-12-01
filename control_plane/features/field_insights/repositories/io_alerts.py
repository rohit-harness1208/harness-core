"""Raw-SQL reads of the ``alerts`` table for the IO Alerts / Insight Summary
screens.

Copied from the ``AsyncSessionLocal`` blocks of
``alerts/services/io_alert_service.py``, which ran ``text()`` queries inside
the service. The service still builds the same SQL text (scope, filters,
ordering); these methods only execute it on the caller's ``AsyncSession``, so
the statements are byte-for-byte the old ones. ``alerts`` belongs to
notifications; it is read only as raw SQL here (no model import).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


class IOAlertRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def scalar(self, sql: str, params: dict[str, Any]) -> Any:
        """The first column of the first row (e.g. a ``count(*)``)."""
        result = await self._session.execute(text(sql), params)
        return result.scalar()

    async def rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Every row as a dict."""
        result = await self._session.execute(text(sql), params)
        return [dict(r) for r in result.mappings().all()]
