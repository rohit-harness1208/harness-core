"""
External raw call features repository: writes to clienta_de.io_raw_call_features (or configured
schema/table) via a direct psycopg2 connection.  Not managed by Alembic.

Required env vars (both must be set or the write is skipped):
    FEATURE_EXTRACTION_DATABASE_SCEHMA  – target schema (e.g. clienta_de)
    FEATURE_EXTRACTION_TABLE_NAME       – target table  (e.g. io_raw_call_features)

Uses the same DB host/credentials as the main DB:
    DATABASE_HOST, DATABASE_PORT, DATABASE_NAME, DATABASE_USERNAME, DATABASE_PASSWORD
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List

import psycopg2
import psycopg2.extras

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def _redact_text(text: str, phrases: List[str]) -> str:
    """Replace each phrase in a plain text string with [REDACTED]."""
    if not text or not phrases:
        return text
    escaped = [
        re.escape(p.strip()) for p in phrases if isinstance(p, str) and p.strip()
    ]
    if not escaped:
        return text
    pattern = re.compile("|".join(f"({p})" for p in escaped), re.IGNORECASE)
    return pattern.sub("[REDACTED]", text)


def upsert(session_id: str, record: Dict[str, Any]) -> None:
    """Write a post-call feature extraction record to the external DB table via raw SQL.

    Silently skips if FEATURE_EXTRACTION_DATABASE_SCEHMA or FEATURE_EXTRACTION_TABLE_NAME
    are not set.

    Column mapping from output_record → external table:
        record["timestamp"]      → timestamp
        (all other columns share the same name)
    """
    schema = os.getenv("FEATURE_EXTRACTION_DATABASE_SCEHMA")
    table = os.getenv("FEATURE_EXTRACTION_TABLE_NAME")
    if not schema or not table:
        logger.debug(
            "External DB write skipped: FEATURE_EXTRACTION_DATABASE_SCEHMA / "
            "FEATURE_EXTRACTION_TABLE_NAME not set"
        )
        return

    host = os.getenv("DATABASE_HOST")
    port = os.getenv("DATABASE_PORT", "5432")
    dbname = os.getenv("DATABASE_NAME")
    user = os.getenv("DATABASE_USERNAME")
    password = os.getenv("DATABASE_PASSWORD") or ""

    if not all([host, dbname, user]):
        logger.warning(
            "External DB write skipped: missing DATABASE_HOST / DATABASE_NAME / DATABASE_USERNAME"
        )
        return

    phrases = record.get("phrases_redacted") or []
    redacted_summary = _redact_text(record.get("summary") or "", phrases)
    redacted_transcript = _redact_text(record.get("transcript") or "", phrases)

    qualified_table = f"{schema}.{table}"
    # ON CONFLICT targets (session_id, brand_key) — brand_key is a generated
    # column (brand[1]) added alongside the composite unique constraint
    # uq_io_raw_call_features_session_brand.  This allows multiple rows per
    # session when a single call produces extractions for more than one product.
    sql = f"""
        INSERT INTO {qualified_table}
            (session_id, run_id, user_id, timestamp, hcp_details, mode_of_meetings,
             duration, summary, transcript, brand, extractions, voice_call_duration)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (session_id, brand_key) DO UPDATE SET
            run_id              = EXCLUDED.run_id,
            user_id             = EXCLUDED.user_id,
            timestamp           = EXCLUDED.timestamp,
            hcp_details         = EXCLUDED.hcp_details,
            mode_of_meetings    = EXCLUDED.mode_of_meetings,
            duration            = EXCLUDED.duration,
            summary             = EXCLUDED.summary,
            transcript          = EXCLUDED.transcript,
            brand               = EXCLUDED.brand,
            extractions         = EXCLUDED.extractions,
            voice_call_duration = EXCLUDED.voice_call_duration
    """

    conn = None
    try:
        conn = psycopg2.connect(
            host=host, port=port, dbname=dbname, user=user, password=password
        )
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    session_id,
                    record.get("run_id"),
                    record.get("user_id"),
                    record.get("timestamp"),
                    psycopg2.extras.Json(record.get("hcp_details")),
                    record.get("mode_of_meetings"),
                    record.get("duration"),
                    redacted_summary,
                    redacted_transcript,
                    record.get("brand"),  # Python list → PostgreSQL text[]
                    psycopg2.extras.Json(record.get("extractions")),
                    record.get("voice_call_duration"),
                ),
            )
        conn.commit()
        logger.info(
            "Feature extraction written to external DB (%s) for session %s",
            qualified_table,
            session_id,
        )
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(
            "Error writing feature extraction to external DB for session %s: %s",
            session_id,
            e,
        )
        raise
    finally:
        if conn:
            conn.close()
