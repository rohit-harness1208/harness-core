"""Identity-resolution helpers for the (now fully live-read) Alerts feature.

There is no `alerts` table read/write path anymore — every alert is fetched
live from the tenant's AlertSourceProvider (see libs.alerts.alert_live_cache)
and filtered in-app by rep. What's left here is only the identity-resolution
plumbing that filtering needs: matching a rep's email/WWID against
hcp_alignment, the shared territory table (unrelated to alert storage).
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select, text

from libs.database.sync_models import User
from libs.database.sync_session import SyncSessionLocal
from libs.logging.logging import get_logger

logger = get_logger(__name__)


def resolve_rep_by_email(email: str) -> Optional[str]:
    """Resolve a source system's rep_email to our internal users.id (string)."""
    if not email:
        return None
    db = SyncSessionLocal()
    try:
        result = db.execute(
            select(User.id).where(User.email_id == email.strip().lower())
        )
        user_id = result.scalar_one_or_none()
        return str(user_id) if user_id else None
    finally:
        db.close()


def resolve_rep_by_wwid(wwid: str) -> Optional[str]:
    """AIDA's numeric rep_id IS J&J's WWID (verified live). Resolves via
    hcp_alignment (the shared territory table, which already carries
    wwid + email) rather than a new mapping table."""
    if not wwid:
        return None
    db = SyncSessionLocal()
    try:
        result = db.execute(
            text(
                "SELECT u.id FROM hcp_alignment a "
                "JOIN users u ON LOWER(u.email_id) = LOWER(a.terr_emp_email_address) "
                "WHERE a.terr_emp_wwid = :wwid LIMIT 1"
            ),
            {"wwid": str(wwid)},
        )
        user_id = result.scalar()
        return str(user_id) if user_id else None
    finally:
        db.close()


def resolve_wwid_by_email(email: str) -> Optional[str]:
    """Reverse of resolve_rep_by_wwid: the current rep's own WWID, needed to
    match a live alert record whose `rep_id` is populated but `rep_email`
    is not (confirmed inconsistent on real AIDA data)."""
    if not email:
        return None
    db = SyncSessionLocal()
    try:
        result = db.execute(
            text(
                "SELECT terr_emp_wwid FROM hcp_alignment "
                "WHERE LOWER(terr_emp_email_address) = LOWER(:email) LIMIT 1"
            ),
            {"email": email},
        )
        wwid = result.scalar()
        return str(wwid) if wwid else None
    finally:
        db.close()


def rep_display_name(email: str) -> Optional[str]:
    """First + last name for a rep's email, via hcp_alignment's own name
    columns — neither `users` (the ACL row) nor a live alert record carries
    a display name, so this is the only place one exists locally."""
    if not email:
        return None
    db = SyncSessionLocal()
    try:
        row = db.execute(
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
    finally:
        db.close()
