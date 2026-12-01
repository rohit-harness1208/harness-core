"""Rep-saved target lists."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import (
    Index,
    Integer,
    String,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.database.base import Base


class RepTargetList(Base):
    """A rep-saved Custom Target List (tenant-agnostic).

    Chat/voice builds a list from a natural-language request; on save the tool
    freezes the exact preview payload into ``snapshot`` so the view tab renders
    it verbatim with no re-query. ``filter_spec`` is retained for reference and
    optional future re-run. Scoped per (tenant_id, user_id).
    """

    __tablename__ = "rep_target_lists"
    # Reads scope by lower(user_id)/lower(tenant_id) (case-insensitive owner match),
    # so the index must be on those expressions or Postgres seq-scans.
    __table_args__ = (
        Index(
            "ix_rep_target_lists_user_tenant",
            text("lower(user_id)"),
            text("lower(tenant_id)"),
        ),
    )

    tenant_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="Tenant name/slug"
    )
    user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="Owning rep (provider_user_id / sub)",
    )
    name: Mapped[str] = mapped_column(
        String(512), nullable=False, comment="Rep-supplied list name"
    )
    filter_spec: Mapped[Optional[dict]] = mapped_column(
        JSONB, nullable=True, comment="FilterSpec used to build the list"
    )
    snapshot: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Frozen full preview payload as shown at save time",
    )
    hcp_count: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="Number of HCPs in the snapshot"
    )
