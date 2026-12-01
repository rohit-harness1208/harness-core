"""The partner CRM-read queries: a rep by email, a page of post-call sessions
(with their count) and the session owners' emails.

Copied from ``partner_api/services/crm_calls_service.list_rep_calls`` (its ORM
queries, unchanged; see that module's docstring for why the author join, the
role gate and the persona-mapping join are what they are). The tables are
other packages', read through stand-ins (``_tables``).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import String, and_, cast, func, or_
from sqlalchemy.orm import Session

from control_plane.features.call_logging.repositories._tables import (
    PersonaMapping,
    Role,
    SessionModel,
    User,
)

_POST_CALL_SESSION_TYPE = "post_call"


class PartnerCallsRepository:
    def __init__(self, session: Session) -> None:
        self._db = session

    def find_user_by_email(self, email: str) -> Any:
        """The user row whose ``email_id`` is ``email.strip().lower()``."""
        db = self._db
        return (
            db.query(User)
            # email_id is already stored normalized-lowercase (see the
            # column's own comment on the model) — comparing directly
            # lets Postgres use its unique index; wrapping the column in
            # func.lower() defeats that on every call.
            .filter(User.email_id == email.strip().lower())
            .first()
        )

    def page_post_call_sessions(
        self,
        provider_user_id: Optional[str],
        filter_by_rep: bool,
        start_date: Optional[date],
        end_date: Optional[date],
        page: int,
        limit: int,
    ) -> tuple[int, list]:
        """``(total, sessions)``: the count and one page of user-authored
        post-call sessions (``session_id``, ``created_at``,
        ``provider_user_id``), newest first."""
        db = self._db
        filters = [
            SessionModel.session_type == _POST_CALL_SESSION_TYPE,
            SessionModel.deleted_at_ms.is_(None),
            # Excludes admin-authored sessions, including ones logged while
            # impersonating a rep — see the module docstring for why.
            Role.role_name == "user",
        ]

        # Resolves the session's TRUE AUTHOR for the role check above — NOT
        # the same key as the provider_user_id join below. Unconditional OR,
        # not gated on auth_broker_sub IS NULL — see the module docstring for
        # why the gated form (as used elsewhere) drops real rows here.
        author_join_condition = or_(
            User.auth_broker_sub == SessionModel.user_id,
            cast(User.id, String) == SessionModel.user_id,
        )

        if filter_by_rep:
            filters.append(SessionModel.provider_user_id == provider_user_id)

        # Plain datetime-range bounds, not func.date(created_at) == ... —
        # wrapping the column in a function prevents Postgres from using its
        # index on created_at for either the count or page query below.
        if start_date is not None:
            filters.append(
                SessionModel.created_at
                >= datetime.combine(start_date, time.min, tzinfo=timezone.utc)
            )
        if end_date is not None:
            filters.append(
                SessionModel.created_at
                < datetime.combine(
                    end_date + timedelta(days=1), time.min, tzinfo=timezone.utc
                )
            )

        # Both queries below join to Role (via User) to enforce the role ==
        # "user" filter above, and to PersonaMapping (via User) to require
        # the author actually be assigned a persona/territory — role alone
        # lets through "user"-role accounts with no real rep assignment (see
        # module docstring). Neither query needs a column from any of these.
        total = (
            db.query(func.count(SessionModel.session_id))
            .join(User, author_join_condition)
            .join(Role, Role.id == User.role_id)
            .join(PersonaMapping, PersonaMapping.user_id == User.id)
            .filter(and_(*filters))
            .scalar()
            or 0
        )

        # Only the 3 columns build_call_record actually uses — Session also
        # carries wide JSONB conversation/summary columns that a full-row
        # SELECT would otherwise pull for every page.
        sessions = (
            db.query(
                SessionModel.session_id,
                SessionModel.created_at,
                SessionModel.provider_user_id,
            )
            .join(User, author_join_condition)
            .join(Role, Role.id == User.role_id)
            .join(PersonaMapping, PersonaMapping.user_id == User.id)
            .filter(and_(*filters))
            # session_id tiebreaker: created_at alone isn't unique (two calls
            # can share a timestamp), and Postgres doesn't guarantee stable
            # order across ties — without this, a tied row can drift between
            # pages or duplicate/skip across separate paginated requests.
            .order_by(SessionModel.created_at.desc(), SessionModel.session_id.desc())
            .offset((page - 1) * limit)
            .limit(limit)
            .all()
        )
        return total, sessions

    def emails_by_provider_user_id(self, provider_user_ids: list[str]) -> list:
        """``(provider_user_id, email_id)`` rows for those provider ids."""
        return (
            self._db.query(User.provider_user_id, User.email_id)
            .filter(User.provider_user_id.in_(provider_user_ids))
            .all()
        )
