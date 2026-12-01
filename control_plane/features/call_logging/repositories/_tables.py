"""Read-only stand-ins for tables other packages own (auth: users, roles;
tenancy: persona_mapping; conversations: sessions), for the partner CRM-read
queries. ``users`` lists every column of the model, in its order, because the
copied query selects the whole row (``db.query(User)``); the others list the
columns the queries use. Types match the models (values bind the same way).
"""

from __future__ import annotations

from sqlalchemy import BigInteger, DateTime, String
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.dialects.postgresql import UUID

from control_plane.database.stand_ins import ModelLike


def _uuid(name: str):
    return sa_column(name, UUID(as_uuid=True))


def _str(name: str, length: int):
    return sa_column(name, String(length))


User = ModelLike(
    sa_table(
        "users",
        _uuid("tenant_id"),
        _str("provider_user_id", 100),
        _str("email_id", 255),
        _uuid("role_id"),
        _str("status", 50),
        _str("app_access_status", 50),
        _str("persona", 100),
        _str("first_name", 255),
        _str("last_name", 255),
        _str("auth_broker_provider", 50),
        _str("auth_broker_sub", 255),
        _uuid("id"),
        sa_column("created_at", DateTime(timezone=True)),
        sa_column("updated_at", DateTime(timezone=True)),
    )
)
Role = ModelLike(sa_table("roles", _uuid("id"), _str("role_name", 100)))
PersonaMapping = ModelLike(
    sa_table("persona_mapping", _uuid("tenant_id"), _uuid("user_id"))
)
SessionModel = ModelLike(
    sa_table(
        "sessions",
        _str("session_id", 255),
        _str("user_id", 255),
        _str("provider_user_id", 255),
        _str("session_type", 50),
        sa_column("deleted_at_ms", BigInteger()),
        sa_column("created_at", DateTime(timezone=True)),
    )
)
