"""Read-only stand-ins for tenancy's ``personas`` and ``persona_mapping``,
joined by the user-management listing (``user_management.py``). Types match
tenancy's models (values bind the same way); only the columns the query uses.
"""

from __future__ import annotations

from sqlalchemy import String
from sqlalchemy import column as sa_column
from sqlalchemy import table as sa_table
from sqlalchemy.dialects.postgresql import UUID

from control_plane.database.stand_ins import ModelLike

Persona = ModelLike(
    sa_table(
        "personas",
        sa_column("id", UUID(as_uuid=True)),
        sa_column("persona_code", String(100)),
    )
)
PersonaMapping = ModelLike(
    sa_table(
        "persona_mapping",
        sa_column("tenant_id", UUID(as_uuid=True)),
        sa_column("user_id", UUID(as_uuid=True)),
        sa_column("persona_id", UUID(as_uuid=True)),
    )
)
