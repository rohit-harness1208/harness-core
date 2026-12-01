"""
Restricted raw call features repository: writes to the restricted schema/table
via a direct psycopg2 connection. Not managed by Alembic.

Required env vars (both must be set or the write is skipped):
    RESTRICTED_DB_FEATURE_EXTRACTION_DATABASE_SCEHMA  – target schema (e.g. restricted_clienta_de)
    RESTRICTED_DB_FEATURE_EXTRACTION_TABLE_NAME       – target table  (e.g. restricted_io_raw_call_features)

Uses the same DB host/credentials as the main DB by default:
    DATABASE_HOST, DATABASE_PORT, DATABASE_NAME, DATABASE_USERNAME, DATABASE_PASSWORD
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Set

import psycopg2
import psycopg2.extras

from libs.logging.logging import get_logger

logger = get_logger(__name__)


def upsert(
    session_id: str,
    record: Dict[str, Any],
    restricted_feature_ids: Optional[Set[str]] = None,
) -> None:
    """Write a post-call feature extraction record to the restricted DB table via raw SQL.

    Only stores features with is_restricted=True in extractions.
    Sensitive fields (hcp_details, mode_of_meetings, duration, summary, transcript) are stored empty.

    Silently skips if RESTRICTED_DB_FEATURE_EXTRACTION_DATABASE_SCEHMA or
    RESTRICTED_DB_FEATURE_EXTRACTION_TABLE_NAME are not set.
    """
    schema = os.getenv("RESTRICTED_DB_FEATURE_EXTRACTION_DATABASE_SCEHMA")
    table = os.getenv("RESTRICTED_DB_FEATURE_EXTRACTION_TABLE_NAME")
    if not schema or not table:
        logger.debug(
            "Restricted DB write skipped: RESTRICTED_DB_FEATURE_EXTRACTION_DATABASE_SCEHMA / "
            "RESTRICTED_DB_FEATURE_EXTRACTION_TABLE_NAME not set"
        )
        return

    host = os.getenv("RESTRICTED_DATABASE_HOST")
    port = os.getenv("RESTRICTED_DATABASE_PORT", "5432")
    dbname = os.getenv("RESTRICTED_DATABASE_NAME")
    user = os.getenv("RESTRICTED_DATABASE_USERNAME")
    password = os.getenv("RESTRICTED_DATABASE_PASSWORD") or ""

    if not all([host, dbname, user]):
        logger.warning(
            "Restricted DB write skipped: missing DATABASE_HOST / DATABASE_NAME / DATABASE_USERNAME"
        )
        return

    # Restricted table: sensitive fields are blanked out.
    # Only extractions with is_restricted=True are stored.
    raw_summary = ""
    raw_transcript = ""

    all_extractions = record.get("extractions") or []
    if restricted_feature_ids:
        restricted_extractions = [
            e for e in all_extractions if e.get("feature_id") in restricted_feature_ids
        ]
    else:
        restricted_extractions = []

    qualified_table = f"{schema}.{table}"
    sql = f"""
        INSERT INTO {qualified_table}
            (session_id, run_id, user_id, timestamp, hcp_details, mode_of_meetings,
             duration, summary, transcript, brand, extractions,
             compliance_flags, compliance_violations, phrases_to_redact,
             voice_call_duration)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (session_id, brand_key) DO UPDATE SET
            run_id               = EXCLUDED.run_id,
            user_id              = EXCLUDED.user_id,
            timestamp            = EXCLUDED.timestamp,
            hcp_details          = EXCLUDED.hcp_details,
            mode_of_meetings     = EXCLUDED.mode_of_meetings,
            duration             = EXCLUDED.duration,
            summary              = EXCLUDED.summary,
            transcript           = EXCLUDED.transcript,
            brand                = EXCLUDED.brand,
            extractions          = EXCLUDED.extractions,
            compliance_flags     = EXCLUDED.compliance_flags,
            compliance_violations = EXCLUDED.compliance_violations,
            phrases_to_redact    = EXCLUDED.phrases_to_redact,
            voice_call_duration  = EXCLUDED.voice_call_duration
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
                    psycopg2.extras.Json(None),  # hcp_details blanked
                    None,  # mode_of_meetings blanked
                    None,  # duration blanked
                    raw_summary,  # summary blanked
                    raw_transcript,  # transcript blanked
                    record.get("brand"),
                    psycopg2.extras.Json(restricted_extractions),
                    psycopg2.extras.Json(record.get("compliance_flags") or {}),
                    psycopg2.extras.Json(record.get("compliance_violations") or []),
                    psycopg2.extras.Json(record.get("phrases_redacted") or []),
                    record.get("voice_call_duration"),
                ),
            )
        conn.commit()
        logger.info(
            "Feature extraction written to restricted DB (%s) for session %s",
            qualified_table,
            session_id,
        )
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(
            "Error writing feature extraction to restricted DB for session %s: %s",
            session_id,
            e,
        )
        raise
    finally:
        if conn:
            conn.close()
