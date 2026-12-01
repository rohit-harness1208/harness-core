"""Resolve a run author's role + persona (sync) for the daily categorizer.

Section 3 categorization must know, per run, WHO authored it:

- **role** — to exclude admin / impersonation test calls. A run's ``user_id``
  is the true author's auth-broker subject (impersonation only sets
  ``provider_user_id``), so the author's ``roles.role_name`` tells us whether
  it's a real field rep (``'user'``) or an internal admin account.
- **persona** — to pick the right taxonomy (tam / msl / tll) and stamp the
  ``run_categories.persona`` column.

Mirrors the identity resolution documented in
``libs/tenant_configs/clienta/compliance/compliance_repository.py`` (author =
``users.auth_broker_sub``, role gate = ``role_name='user'``).

Sync (``SyncSessionLocal``) so the categorizer — which runs synchronously — can
call it directly.
"""

from __future__ import annotations

from typing import Iterable

from sqlalchemy import select

from libs.database.sync_models import Persona, PersonaMapping, Role, User
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)

# Real field reps only. Any other role is an internal/admin account whose
# activity (incl. impersonation "test as rep") must not enter the categorized
# pool. See BASE_APPLICATION_ROLES in libs/acls/acl_constants.py.
FIELD_REP_ROLE = "user"


def get_author_role_persona_map(
    auth_broker_subs: Iterable[str],
) -> dict[str, dict[str, str | None]]:
    """Map each author sub → ``{"role_name": str|None, "persona": str|None}``.

    - ``role_name`` / ``persona`` are lowercased; ``None`` when unresolved
      (sub not in ``users``, no role, or no persona mapping).
    - A sub absent from the returned dict means no matching ``users`` row
      (orphan author) — callers treat that as "not a field rep" and exclude it.
    - If a user has multiple persona mappings, the first non-null persona_code
      is used (a field rep is effectively single-persona here).
    """
    subs = [s for s in {s for s in auth_broker_subs if s}]
    if not subs:
        return {}

    out: dict[str, dict[str, str | None]] = {}
    with SyncSessionLocal() as session:
        rows = session.execute(
            select(
                User.auth_broker_sub,
                Role.role_name,
                Persona.persona_code,
            )
            .select_from(User)
            .outerjoin(Role, Role.id == User.role_id)
            .outerjoin(PersonaMapping, PersonaMapping.user_id == User.id)
            .outerjoin(Persona, Persona.id == PersonaMapping.persona_id)
            .where(User.auth_broker_sub.in_(subs))
        ).all()

    for sub, role_name, persona_code in rows:
        entry = out.setdefault(sub, {"role_name": None, "persona": None})
        if role_name and entry["role_name"] is None:
            entry["role_name"] = role_name.strip().lower() or None
        if persona_code and entry["persona"] is None:
            entry["persona"] = persona_code.strip().lower() or None
    return out
