"""Moved to control_plane.database.models; re-exported until the refactor ships.

HcpPublication is stale and stays here.
"""

from __future__ import annotations

import uuid
from typing import Optional

import sqlalchemy as sa
from sqlalchemy import BigInteger, Boolean, Integer, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.database.base import Base
from control_plane.database.models.analytics import (
    DatasetRefreshLog,
    InsightQualityScore,
    PostCallFeatureExtraction,
    RunCategory,
)
from control_plane.database.models.auth import Role, User, UserManagementAuditTrail
from control_plane.database.models.call_logging import ExternalCrmMapping
from control_plane.database.models.conversations import (
    Feedback,
    Run,
    Session,
    UserPreference,
)
from control_plane.database.models.field_insights import RepTargetList
from control_plane.database.models.notifications import Alert, Notification
from control_plane.database.models.tenancy import (
    FeatureAccessFeature,
    FeatureAccessUserGroup,
    Persona,
    PersonaMapping,
    Tenant,
    TenantSetting,
)

__all__ = [
    "Alert",
    "DatasetRefreshLog",
    "ExternalCrmMapping",
    "FeatureAccessFeature",
    "FeatureAccessUserGroup",
    "Feedback",
    "HcpPublication",
    "InsightQualityScore",
    "Notification",
    "Persona",
    "PersonaMapping",
    "PostCallFeatureExtraction",
    "RepTargetList",
    "Role",
    "Run",
    "RunCategory",
    "Session",
    "Tenant",
    "TenantSetting",
    "User",
    "UserManagementAuditTrail",
    "UserPreference",
]


class HcpPublication(Base):
    """One row per (clienta_id × publication_id_external)."""

    __tablename__ = "hcp_publication"

    # Override Base.id — this table uses hcp_publication_id as PK
    id = None  # type: ignore[assignment]
    hcp_publication_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        nullable=False,
    )

    clienta_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    publication_id_external: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    journal_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_date: Mapped[Optional[sa.Date]] = mapped_column(
        sa.Date, nullable=True, index=True
    )
    topic: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pub_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_verified_by_hcp: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=sa.text("false")
    )
    is_clinical_trial: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=sa.text("false")
    )
    nct_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_sponsor: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_phase: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_coauthors: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    authorship_position: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    src_cd: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "clienta_id",
            "publication_id_external",
            name="uq_hcp_publication_clienta_pub",
        ),
    )
