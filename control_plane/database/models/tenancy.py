"""Tenants, their settings and personas, and feature access."""

from __future__ import annotations

import uuid
from datetime import date
from typing import TYPE_CHECKING, List, Optional

import sqlalchemy as sa
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY as PgArray
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from control_plane.database.base import Base

if TYPE_CHECKING:
    from control_plane.database.models.auth import Role, User


class Tenant(Base):
    """
    Tenant table (from dev-<tenant>-harness-tenants).

    Business key is tenant_name (e.g. '<tenant>'). UUID id is primary key.
    """

    __tablename__ = "tenants"

    tenant_name: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        index=True,
        nullable=False,
        comment="Business key (e.g. '<tenant>')",
    )

    # Relationships (no cascade)
    roles: Mapped[List["Role"]] = relationship("Role", back_populates="tenant")
    users: Mapped[List["User"]] = relationship("User", back_populates="tenant")


class TenantSetting(Base):
    """
    Tenant-specific settings storage (theme, feature flags, menu options, etc.).

    One row per (tenant_name, setting_key). Use setting_key='app_settings' for
    the full tenant settings JSON (theme, feature_flags, menu_options).
    """

    __tablename__ = "tenant_settings"
    __table_args__ = (
        UniqueConstraint(
            "tenant_name", "setting_key", name="uq_tenant_settings_tenant_key"
        ),
    )

    tenant_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Tenant identifier",
    )
    setting_key: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Setting key (e.g. 'app_settings', 'user_identifier_config')",
    )
    setting_value: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        comment="JSON configuration value",
    )


class Persona(Base):
    """
    Personas table — defines available persona types per tenant.

    Lookup table for persona codes (e.g. 'KAM', 'OS', 'MSL') and their display names,
    scoped to a tenant.
    """

    __tablename__ = "personas"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to tenants",
    )
    persona_code: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Programmatic persona code (e.g. 'KAM', 'OS', 'MSL')",
    )
    name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="Human-readable persona name",
    )

    __table_args__ = (
        UniqueConstraint("tenant_id", "persona_code", name="uq_personas_tenant_code"),
    )

    # Relationship
    persona_mappings: Mapped[List["PersonaMapping"]] = relationship(
        "PersonaMapping", back_populates="persona"
    )


class PersonaMapping(Base):
    """
    Persona mapping table — maps a user within a tenant to a persona.

    Links tenant + user + persona (from personas table).
    """

    __tablename__ = "persona_mapping"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to tenants",
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Foreign key to users",
    )
    persona_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("personas.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="Foreign key to personas",
    )
    product: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Primary product / brand assignment for the user persona mapping",
    )
    ta: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Primary therapeutic-area assignment for the user persona mapping",
    )
    sub_ta: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Primary sub-therapeutic-area assignment for the user persona mapping",
    )
    sub_tas: Mapped[Optional[list[str]]] = mapped_column(
        PgArray(String(100)),
        nullable=True,
        comment="Sub therapeutic areas / sleeves (e.g. ['bladder', 'lung', 'heme']). Use this instead of sub_ta.",
    )
    ecosystem_code: Mapped[Optional[list[str]]] = mapped_column(
        PgArray(String(100)),
        nullable=True,
        comment="Ordered ecosystem-code assignments for the user persona mapping",
    )
    ecosystem_name: Mapped[Optional[list[str]]] = mapped_column(
        PgArray(String(500)),
        nullable=True,
        comment="Ordered ecosystem-name assignments for the user persona mapping",
    )
    assignment_start_date: Mapped[Optional[list[date]]] = mapped_column(
        PgArray(Date),
        nullable=True,
        comment="Ordered assignment start dates for the user persona mapping",
    )
    assignment_end_date: Mapped[Optional[list[date]]] = mapped_column(
        PgArray(Date),
        nullable=True,
        comment="Ordered assignment end dates for the user persona mapping",
    )
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_persona_mapping_tenant_user"),
    )

    # Relationships
    persona: Mapped["Persona"] = relationship(
        "Persona", back_populates="persona_mappings"
    )


# ---------------------------------------------------------------------------
# Feature access management (migration feature_access_001).
#
# ``tenant_id`` here is the tenant KEY (``tenants.tenant_name``, e.g. "clienta"),
# the same string ``tenant_settings.tenant_name`` and
# ``admin_gate.require_tenant`` use — not the ``tenants.id`` UUID. Rows are
# soft-deleted (``deleted_at``); every read filters ``deleted_at IS NULL``,
# which is also the predicate of both partial unique indexes, so those indexes
# serve the tenant-scoped reads too (no separate ``tenant_id`` index).
# Audit entries go to the shared ``user_management_audit_trail`` table, see
# ``libs.database.feature_access_repository``.
# ---------------------------------------------------------------------------


class FeatureAccessFeature(Base):
    """One feature flag per tenant: master switch + groups + rule."""

    __tablename__ = "feature_access_features"

    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_key: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=sa.false(), comment="Master switch"
    )
    group_ids: Mapped[list[uuid.UUID]] = mapped_column(
        PgArray(UUID(as_uuid=True)),
        nullable=False,
        server_default=sa.text("'{}'::uuid[]"),
        comment="Logical refs to feature_access_user_groups.id (app-checked, no FK)",
    )
    rule: Mapped[dict] = mapped_column(
        JSONB, nullable=False, comment="{match: any|all, conditions: [...]}"
    )
    created_by: Mapped[str] = mapped_column(String(255), nullable=False)
    updated_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    deleted_at: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="NULL means active"
    )
    deleted_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    __table_args__ = (
        Index(
            "uq_feature_access_features_tenant_key",
            "tenant_id",
            "feature_key",
            unique=True,
            postgresql_where=sa.text("deleted_at IS NULL"),
        ),
        Index(
            "ix_feature_access_features_group_ids",
            "group_ids",
            postgresql_using="gin",
        ),
        Index("ix_feature_access_features_rule", "rule", postgresql_using="gin"),
        sa.CheckConstraint(
            "feature_key ~ '^[a-z][a-z0-9_]{2,63}$'",
            name="ck_feature_access_features_key_format",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(rule -> 'conditions') = 'array'",
            name="ck_feature_access_features_rule_conditions",
        ),
    )


class FeatureAccessUserGroup(Base):
    """A named set of people in a tenant, keyed by email or users.id."""

    __tablename__ = "feature_access_user_groups"

    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    identified_by: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="'email' or 'user_id' (users.id)"
    )
    identifier_value: Mapped[list[str]] = mapped_column(
        PgArray(Text),
        nullable=False,
        server_default=sa.text("'{}'::text[]"),
        comment="Group members, normalized lowercase",
    )
    created_by: Mapped[str] = mapped_column(String(255), nullable=False)
    updated_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    deleted_at: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True), nullable=True, comment="NULL means active"
    )
    deleted_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    __table_args__ = (
        Index(
            "uq_feature_access_user_groups_tenant_name",
            "tenant_id",
            "name",
            unique=True,
            postgresql_where=sa.text("deleted_at IS NULL"),
        ),
        Index(
            "ix_feature_access_user_groups_identifier_value",
            "identifier_value",
            postgresql_using="gin",
        ),
        sa.CheckConstraint(
            "identified_by IN ('email', 'user_id')",
            name="ck_feature_access_user_groups_identified_by",
        ),
    )
