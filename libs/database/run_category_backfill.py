"""One-shot backfill helpers for the ENG-646 persona rollout.

Populate ``run_categories.persona`` on rows that predate the persona column,
so Section 3 works immediately instead of waiting for the daily job to
accumulate a month of new data. Two deterministic DB operations (the LLM
re-categorization of MSL/TLL runs is orchestrated by
``scripts/backfill_run_category_personas.py`` on top of these):

1. ``stamp_personas_from_authors`` — set ``persona`` from each row's author
   (``run_categories.user_id`` → ``users.auth_broker_sub`` → role + persona).
   Field reps (``role='user'``) get their persona, defaulting to ``tam`` when
   unmapped; admin/impersonation and orphan authors are left ``NULL`` (Section
   3 excludes them). TAM row *categories* are already valid, so this alone
   makes TAM correct.
2. ``list_recategorization_candidates`` / ``delete_run_category_rows`` — the
   MSL/TLL pre-call rows carry the *old TAM* buckets, so they are deleted and
   re-categorized with the new taxonomies by the orchestration script.

All sync (``SyncSessionLocal``) — matches the categorizer's execution model.
Idempotent and safe to re-run.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from sqlalchemy import text

from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)

DEFAULT_PERSONA = "tam"
FIELD_REP_ROLE = "user"

# Resolve one persona per author (DISTINCT ON dedupes multi-mapping users;
# non-null persona_code wins via the ORDER BY). Admins/other roles → NULL, so
# the WHERE ``a.persona IS NOT NULL`` in the UPDATE leaves their rows untouched.
_AUTHOR_PERSONA_SUBQUERY = """
    SELECT DISTINCT ON (u.auth_broker_sub)
           u.auth_broker_sub AS sub,
           CASE WHEN lower(r.role_name) = :field_rep_role
                THEN COALESCE(NULLIF(lower(p.persona_code), ''), :default_persona)
                ELSE NULL END AS persona
    FROM public.users u
    LEFT JOIN public.roles r ON r.id = u.role_id
    LEFT JOIN public.persona_mapping pm ON pm.user_id = u.id
    LEFT JOIN public.personas p ON p.id = pm.persona_id
    WHERE u.auth_broker_sub IS NOT NULL
    ORDER BY u.auth_broker_sub, p.persona_code NULLS LAST
"""


def stamp_personas_from_authors(*, dry_run: bool = False) -> dict:
    """Set ``persona`` on existing rows from each row's author.

    Only touches rows whose author resolves to a field rep (persona non-NULL)
    and whose current persona differs (idempotent). Returns
    ``{"matched": int, "updated": int, "dry_run": bool}`` where ``matched`` is
    how many rows would change.
    """
    params = {"field_rep_role": FIELD_REP_ROLE, "default_persona": DEFAULT_PERSONA}

    count_sql = text(
        f"""
        SELECT COUNT(*)
        FROM public.run_categories rc
        JOIN ({_AUTHOR_PERSONA_SUBQUERY}) a ON rc.user_id = a.sub
        WHERE a.persona IS NOT NULL
          AND rc.persona IS DISTINCT FROM a.persona
        """
    )
    update_sql = text(
        f"""
        UPDATE public.run_categories rc
        SET persona = a.persona, updated_at = now()
        FROM ({_AUTHOR_PERSONA_SUBQUERY}) a
        WHERE rc.user_id = a.sub
          AND a.persona IS NOT NULL
          AND rc.persona IS DISTINCT FROM a.persona
        """
    )

    with SyncSessionLocal() as session:
        matched = int(session.execute(count_sql, params).scalar() or 0)
        if dry_run:
            logger.info(f"[dry-run] persona stamp would update {matched} rows")
            return {"matched": matched, "updated": 0, "dry_run": True}
        result = session.execute(update_sql, params)
        session.commit()
        updated = result.rowcount or 0
        logger.info(f"persona stamp updated {updated} rows")
        return {"matched": matched, "updated": updated, "dry_run": False}


def list_recategorization_candidates(
    *,
    personas: Sequence[str] = ("msl", "tll"),
    run_types: Sequence[str] = ("text", "voice"),
) -> list[dict]:
    """Distinct runs needing re-categorization: rows whose (stamped) persona is
    in ``personas`` and run_type in ``run_types`` — i.e. MSL/TLL pre-call runs
    still holding old TAM buckets. Returns ``[{run_id, session_id, user_id,
    persona}, ...]``.

    Run AFTER ``stamp_personas_from_authors`` so ``persona`` is populated.
    """
    sql = text(
        """
        SELECT DISTINCT run_id, session_id, user_id, persona
        FROM public.run_categories
        WHERE persona = ANY(:personas) AND run_type = ANY(:run_types)
        """
    )
    with SyncSessionLocal() as session:
        rows = session.execute(
            sql, {"personas": list(personas), "run_types": list(run_types)}
        ).all()
    return [
        {
            "run_id": r.run_id,
            "session_id": r.session_id,
            "user_id": r.user_id,
            "persona": r.persona,
        }
        for r in rows
    ]


def delete_run_category_rows(run_ids: Iterable[str]) -> int:
    """Delete all ``run_categories`` rows for the given run_ids. Returns the
    number of rows deleted."""
    ids = [rid for rid in run_ids if rid]
    if not ids:
        return 0
    with SyncSessionLocal() as session:
        result = session.execute(
            text("DELETE FROM public.run_categories WHERE run_id = ANY(:ids)"),
            {"ids": ids},
        )
        session.commit()
        deleted = result.rowcount or 0
        logger.info(f"deleted {deleted} run_categories rows for re-categorization")
        return deleted
