"""Users, their roles, and the user-management audit trail."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, List, Optional

import sqlalchemy as sa
from sqlalchemy import (
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from control_plane.database.base import Base

if TYPE_CHECKING:
    from control_plane.database.models.tenancy import Tenant


class Role(Base):
    """
    Role table (from dev-<tenant>-harness-ACL-RoleMapping).

    DynamoDB PK is composite string 'tenant_id:role_name'. We use tenant_id (FK)
    + role_name with a unique constraint.
    """

    __tablename__ = "roles"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        nullable=False,
        index=True,
        comment="Foreign key to tenants",
    )
    role_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Programmatic role name (e.g. 'acme_admin', 'user')",
    )
    display_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="Human-readable name (e.g. 'acme Admin', 'User')",
    )
    allowed_scopes: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Array of scope strings (from allowedScopes)",
    )
    creator: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Entity that created the role (e.g. 'system')",
    )

    __table_args__ = (
        UniqueConstraint("tenant_id", "role_name", name="uq_roles_tenant_id_role_name"),
    )

    # Relationships (no cascade)
    tenant: Mapped["Tenant"] = relationship("Tenant", back_populates="roles")
    users: Mapped[List["User"]] = relationship("User", back_populates="role")


class User(Base):
    """
    User table (from dev-<tenant>-harness-ACL).

    ACL stores id, tenant_id, provider_user_id, email_id, role (string),
    status, app_access_status, persona. We reference Role via role_id (FK).
    """

    __tablename__ = "users"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        nullable=False,
        index=True,
        comment="Foreign key to tenants",
    )
    provider_user_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="OAuth provider user ID (e.g. 'bgoodell', 'melkotev')",
    )
    email_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        unique=True,
        index=True,
        comment="User email (normalized lowercase); NULL when not set (e.g. TAM-only users)",
    )
    role_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("roles.id"),
        nullable=False,
        index=True,
        comment="Foreign key to roles",
    )
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="active",
        index=True,
        comment="active | inactive | invited | archived",
    )
    app_access_status: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Application access status",
    )
    persona: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        index=True,
        comment="Persona type (e.g. 'tam', 'hcp')",
    )
    first_name: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="User first name",
    )
    last_name: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="User last name",
    )
    auth_broker_provider: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Auth broker provider: 'cognito' or 'aad'",
    )
    auth_broker_sub: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Subject/OID from the auth broker (Cognito sub or AAD oid)",
    )

    # Relationships
    tenant: Mapped["Tenant"] = relationship("Tenant", back_populates="users")
    role: Mapped["Role"] = relationship("Role", back_populates="users")


class UserManagementAuditTrail(Base):
    """
    Immutable audit log for user management write operations (create, update, delete).

    Inherits updated_at from Base for schema compatibility but it is never
    meaningful -- audit records are write-once, never modified.

    TEMPORARY: also holds event_type="AAD_TOKEN_EXCHANGE" rows (one per AAD
    /token call, written by libs.commons.auth.aad_token_audit) while AADSTS
    login failures are investigated.
    """

    __tablename__ = "user_management_audit_trail"

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        nullable=False,
        index=True,
    )
    # Also AAD_TOKEN_EXCHANGE (TEMPORARY). Only the Python comment is
    # updated: changing `comment=` would be migration drift.
    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="USER_CREATE, USER_UPDATE, USER_DELETE",
    )
    action: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        comment="CREATE, UPDATE, DELETE",
    )
    actor_user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Cognito sub of the admin performing the action",
    )
    actor_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    target_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="SUCCESS",
    )
    details: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    error_message: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    actor_ip: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    __table_args__ = (
        # Feature-access audit feed: newest first per tenant, keyset-paged on
        # (created_at, id). Partial, so the AAD/user-management rows that make
        # up most of this table don't bloat it (migration feature_access_001).
        Index(
            "ix_um_audit_feature_access_feed",
            "tenant_id",
            sa.text("created_at DESC"),
            sa.text("id DESC"),
            postgresql_where=sa.text("event_type LIKE 'FEATURE_ACCESS_%'"),
        ),
    )
