"""Read-only stand-ins for tables other features own (auth: users, roles;
tenancy: tenants, personas, persona_mapping; conversations: sessions, runs).

Only a table's owner may import its model, so analytics reads them through
``table()`` stand-ins with the models' column types (values bind the same
way). ``ModelLike`` (``control_plane.database.stand_ins``) makes a stand-in read like the model in the copied query
code: ``User.email_id`` is the column, ``.join(Tenant, ...)`` /
``.select_from(User)`` / ``.correlate(SessionModel)`` take it as the table, and
``SessionModel.alias()`` stands in for ``aliased(SessionModel)``. The SQL is
the same (checked by the repositories' compiled-SQL parity tests).
"""

from __future__ import annotations

from sqlalchemy import BigInteger, DateTime, String
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.dialects.postgresql import JSONB, UUID

from control_plane.database.stand_ins import ModelLike


def _uuid(name: str):
    return sa_column(name, UUID(as_uuid=True))


def _str(name: str, length: int):
    return sa_column(name, String(length))


User = ModelLike(
    sa_table(
        "users",
        _uuid("id"),
        _uuid("tenant_id"),
        _uuid("role_id"),
        _str("provider_user_id", 100),
        _str("email_id", 255),
        _str("auth_broker_sub", 255),
        _str("status", 50),
        _str("first_name", 255),
        _str("last_name", 255),
    )
)
Tenant = ModelLike(sa_table("tenants", _uuid("id"), _str("tenant_name", 100)))
Role = ModelLike(sa_table("roles", _uuid("id"), _str("role_name", 100)))
Persona = ModelLike(
    sa_table(
        "personas",
        _uuid("id"),
        _uuid("tenant_id"),
        _str("persona_code", 100),
        _str("name", 255),
    )
)
PersonaMapping = ModelLike(
    sa_table(
        "persona_mapping",
        _uuid("tenant_id"),
        _uuid("user_id"),
        _uuid("persona_id"),
        _str("ta", 100),
    )
)
SessionModel = ModelLike(
    sa_table(
        "sessions",
        _str("session_id", 255),
        _str("user_id", 255),
        _str("provider_user_id", 255),
        _str("session_type", 50),
        _str("post_call_crm_logging_status", 50),
        _str("source", 50),
        sa_column("deleted_at_ms", BigInteger()),
        sa_column("created_at", DateTime(timezone=True)),
    )
)
Run = ModelLike(
    sa_table(
        "runs",
        _str("session_id", 255),
        _str("run_id", 255),
        _str("user_id", 255),
        sa_column("data", JSONB()),
        sa_column("created_at", DateTime(timezone=True)),
    )
)
