"""The names of every table an ORM class maps.

For code that checks a table name it was given (e.g. a client's guard on
model-written SQL) against the tables that exist. Equals the set the old code
built from ``libs.database.sync_base``'s ``Base`` / ``BusinessKeyBase``
metadata after importing ``libs.database.sync_models`` and
``libs.database.hcp_structured_models``: the Harness tables plus the client-data
tables (``models.field_insights.hcp_structured``, on a metadata of their own).
"""

from __future__ import annotations


def mapped_table_names() -> frozenset[str]:
    """Every mapped table's name (no schema). Imports the models when called."""
    from control_plane.database import models  # noqa: F401 - registers the tables
    from control_plane.database.base import Base
    from control_plane.database.models.field_insights.hcp_structured import (
        ClientDataBase,
    )

    return frozenset(
        table.name
        for metadata in (Base.metadata, ClientDataBase.metadata)
        for table in metadata.tables.values()
    )


__all__ = ["mapped_table_names"]
