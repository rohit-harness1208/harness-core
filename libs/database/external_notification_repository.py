"""
External notification repository: reads today's alert records from an external
schema/table via a direct psycopg2 connection. Read-only — no deletes.

Required env vars (both must be set or reads are skipped):
    NOTIFICATION_ALERTS_DATABASE_SCHEMA  – source schema (e.g. clienta_notification)
    NOTIFICATION_ALERTS_TABLE_NAME       – source table  (e.g. read_notification)

Uses the same DB host/credentials as the main DB:
    DATABASE_HOST, DATABASE_PORT, DATABASE_NAME, DATABASE_USERNAME, DATABASE_PASSWORD

Table schema expected:
    id          text / uuid  (primary key)
    user_id     text
    header      text
    body        text
    created_at  timestamp
    updated_at  timestamp
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _get_connection() -> Optional[psycopg2.extensions.connection]:
    """Open a psycopg2 connection using the standard DB env vars."""
    host = os.getenv("DATABASE_HOST")
    port = os.getenv("DATABASE_PORT", "5432")
    dbname = os.getenv("DATABASE_NAME")
    user = os.getenv("DATABASE_USERNAME")
    password = os.getenv("DATABASE_PASSWORD") or ""

    if not all([host, dbname, user]):
        logger.warning(
            "External notification DB read skipped: missing "
            "DATABASE_HOST / DATABASE_NAME / DATABASE_USERNAME"
        )
        return None

    return psycopg2.connect(
        host=host, port=port, dbname=dbname, user=user, password=password
    )


def fetch_todays_records(
    chunk_size: int = 100, offset: int = 0
) -> List[Dict[str, Any]]:
    """
    Fetch notification records whose created_at date equals today (UTC).

    Returns up to `chunk_size` rows starting at `offset`.
    Returns an empty list if env vars are not configured or on error.
    """
    schema = os.getenv("NOTIFICATION_ALERTS_DATABASE_SCHEMA")
    table = os.getenv("NOTIFICATION_ALERTS_TABLE_NAME")

    if not schema or not table:
        logger.debug(
            "External notification read skipped: "
            "NOTIFICATION_ALERTS_DATABASE_SCHEMA / NOTIFICATION_ALERTS_TABLE_NAME not set"
        )
        return []

    qualified_table = f"{schema}.{table}"
    sql = f"""
        SELECT id, user_id, header, body, created_at, updated_at
        FROM {qualified_table}
        WHERE created_at::date = CURRENT_DATE
        ORDER BY created_at ASC
        LIMIT %s OFFSET %s
    """

    conn = None
    try:
        conn = _get_connection()
        if conn is None:
            return []

        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (chunk_size, offset))
            rows = cur.fetchall()
            return [dict(row) for row in rows]

    except Exception as e:
        logger.error(
            "Error reading external notification records from %s: %s",
            qualified_table,
            e,
        )
        return []
    finally:
        if conn:
            conn.close()
