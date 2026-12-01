"""Identity-resolution helpers for the (fully live-read) Alerts feature.

Copied from ``libs/database/alert_repository.py``. There is no ``alerts`` table
read/write path here — every alert is fetched live from the tenant's
AlertSourceProvider (see ``services/alert_live_source.py``) and filtered in-app
by rep. What's left is the identity-resolution plumbing that filtering needs:
matching a rep's email/WWID against ``hcp_alignment``, the shared territory
table (unrelated to alert storage).

Changes: functions became methods of ``AlertIdentityRepository``, which is
given the caller's ``Session`` (reads only, same SQL). ``users`` belongs to
auth, so the one ORM query reads it through a lightweight ``table()`` stand-in
(the same ``SELECT users.id ... WHERE users.email_id = ...``).
"""

from __future__ import annotations

from typing import Optional

from libs.logging.logging import get_logger
from sqlalchemy import column as sa_column
from sqlalchemy import select, text
from sqlalchemy import table as sa_table
from sqlalchemy.orm import Session

logger = get_logger(__name__)

# Core stand-in for the two ``users`` columns read here (the model belongs to
# auth; only its repositories may import it).
_USERS = sa_table("users", sa_column("id"), sa_column("email_id"))


class AlertIdentityRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def resolve_rep_by_email(self, email: str) -> Optional[str]:
        """Resolve a source system's rep_email to our internal users.id (string)."""
        if not email:
            return None
        result = self._session.execute(
            select(_USERS.c.id).where(_USERS.c.email_id == email.strip().lower())
        )
        user_id = result.scalar_one_or_none()
        return str(user_id) if user_id else None

    def resolve_rep_by_wwid(self, wwid: str) -> Optional[str]:
        """The alert source's numeric rep_id is the client's employee WWID
        (verified live). Resolves via hcp_alignment (the shared territory
        table, which already carries wwid + email) rather than a new mapping
        table."""
        if not wwid:
            return None
        result = self._session.execute(
            text(
                "SELECT u.id FROM hcp_alignment a "
                "JOIN users u ON LOWER(u.email_id) = LOWER(a.terr_emp_email_address) "
                "WHERE a.terr_emp_wwid = :wwid LIMIT 1"
            ),
            {"wwid": str(wwid)},
        )
        user_id = result.scalar()
        return str(user_id) if user_id else None

    def resolve_wwid_by_email(self, email: str) -> Optional[str]:
        """Reverse of resolve_rep_by_wwid: the current rep's own WWID, needed to
        match a live alert record whose `rep_id` is populated but `rep_email`
        is not (confirmed inconsistent on real alert-source data)."""
        if not email:
            return None
        result = self._session.execute(
            text(
                "SELECT terr_emp_wwid FROM hcp_alignment "
                "WHERE LOWER(terr_emp_email_address) = LOWER(:email) LIMIT 1"
            ),
            {"email": email},
        )
        wwid = result.scalar()
        return str(wwid) if wwid else None

    def rep_display_name(self, email: str) -> Optional[str]:
        """First + last name for a rep's email, via hcp_alignment's own name
        columns — neither `users` (the ACL row) nor a live alert record carries
        a display name, so this is the only place one exists locally."""
        if not email:
            return None
        row = self._session.execute(
            text(
                "SELECT terr_emp_first_name, terr_emp_last_name FROM hcp_alignment "
                "WHERE LOWER(terr_emp_email_address) = LOWER(:email) LIMIT 1"
            ),
            {"email": email},
        ).first()
        if not row:
            return None
        name = " ".join(p for p in row if p)
        return name or None
