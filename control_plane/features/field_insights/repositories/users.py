"""The one ``users`` read the target-list service needs: a rep's
``provider_user_id`` from their users-table ``id`` or ``auth_broker_sub``.

Copied from ``_resolve_provider_user_id`` in
``target_lists/services/target_list_service.py``, which queried
``libs.database.sync_models.User`` inside the service. Same query
(``SELECT users.provider_user_id ... WHERE id = :id OR auth_broker_sub = :sub
LIMIT 1``). ``users`` belongs to auth, so it is read through a ``table()``
stand-in with the model's column types (so values bind the same way).
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import String, or_, select
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Session

_USERS = sa_table(
    "users",
    sa_column("id", UUID(as_uuid=True)),
    sa_column("auth_broker_sub", String(255)),
    sa_column("provider_user_id", String(100)),
)


class UserHandleRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def provider_user_id_for(
        self, uid: Optional[str], sub: Optional[str]
    ) -> Optional[str]:
        """The first matching row's ``provider_user_id``, or None."""
        conds = []
        if uid:
            conds.append(_USERS.c.id == uid)
        if sub:
            conds.append(_USERS.c.auth_broker_sub == sub)
        if not conds:
            return None
        row = self._session.execute(
            select(_USERS.c.provider_user_id).where(or_(*conds)).limit(1)
        ).first()
        return row[0] if row else None
