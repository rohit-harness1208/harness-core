from __future__ import annotations

import os
import re
from typing import Any

import psycopg2
import psycopg2.extras

_ALLOWED_READ_ONLY_PATTERN = re.compile(r"^\s*(SELECT|WITH|EXPLAIN)\b", re.IGNORECASE)
_WRITE_OP_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|GRANT|REVOKE|COPY)\b",
    re.IGNORECASE,
)


def _get_connection():
    return psycopg2.connect(
        host=os.getenv("DATABASE_HOST"),
        port=os.getenv("DATABASE_PORT", "5432"),
        user=os.getenv("DATABASE_USERNAME"),
        password=os.getenv("DATABASE_PASSWORD", ""),
        dbname=os.getenv("HCP_DB_NAME") or os.getenv("DATABASE_NAME", "acme_hcp"),
    )


def _strip_sql_literals_and_comments(sql: str) -> str:
    result: list[str] = []
    i = 0
    state: str | None = None

    while i < len(sql):
        char = sql[i]
        next_char = sql[i + 1] if i + 1 < len(sql) else ""

        if state is None:
            if char == "'" and state is None:
                state = "single_quote"
                result.append(" ")
                i += 1
                continue
            if char == '"' and state is None:
                state = "double_quote"
                result.append(" ")
                i += 1
                continue
            if char == "-" and next_char == "-":
                state = "line_comment"
                result.extend([" ", " "])
                i += 2
                continue
            if char == "/" and next_char == "*":
                state = "block_comment"
                result.extend([" ", " "])
                i += 2
                continue
            result.append(char)
            i += 1
            continue

        if state == "single_quote":
            if char == "'" and next_char == "'":
                result.extend([" ", " "])
                i += 2
                continue
            if char == "'":
                state = None
            result.append(" ")
            i += 1
            continue

        if state == "double_quote":
            if char == '"' and next_char == '"':
                result.extend([" ", " "])
                i += 2
                continue
            if char == '"':
                state = None
            result.append(" ")
            i += 1
            continue

        if state == "line_comment":
            if char == "\n":
                state = None
                result.append("\n")
            else:
                result.append(" ")
            i += 1
            continue

        if state == "block_comment":
            if char == "*" and next_char == "/":
                state = None
                result.extend([" ", " "])
                i += 2
                continue
            result.append("\n" if char == "\n" else " ")
            i += 1

    return "".join(result)


def _validate_read_only_sql(sql: str) -> None:
    normalized_sql = _strip_sql_literals_and_comments(sql or "").strip()
    if not normalized_sql:
        raise ValueError("SQL query must not be empty.")

    if normalized_sql.endswith(";"):
        normalized_sql = normalized_sql[:-1].rstrip()

    if ";" in normalized_sql:
        raise ValueError("Only a single read-only statement is permitted.")

    if not _ALLOWED_READ_ONLY_PATTERN.match(normalized_sql):
        raise ValueError(
            "Only SELECT, WITH, or EXPLAIN statements are permitted in read-only query execution."
        )

    if _WRITE_OP_PATTERN.search(normalized_sql):
        raise ValueError(
            "Write operations are not permitted in read-only query execution."
        )


def run_read_only_query(sql: str, params: dict | None = None) -> list[dict[str, Any]]:
    _validate_read_only_sql(sql)

    conn = _get_connection()
    try:
        conn.set_session(readonly=True, autocommit=False)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            return [dict(row) for row in rows]
    finally:
        conn.close()
