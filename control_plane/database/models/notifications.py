"""Notifications and alerts."""

from __future__ import annotations

from typing import Optional

import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY as PgArray
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.database.base import Base


class Notification(Base):
    """
    Notifications table (from dev-<tenant>-harness-Notifications).

    DynamoDB PK: notificationId. Stores in-app/push notification records.
    Timestamps (created_at, updated_at, etc.) are Unix seconds.
    """

    __tablename__ = "notifications"

    notification_id: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
        comment="Business key (notificationId)",
    )
    user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="userId",
    )
    sent_by: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="sentBy",
    )
    status: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        index=True,
        comment="queued, sent, failed",
    )
    queued_at: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        comment="Unix seconds",
    )
    created_at_sec: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        index=True,
        comment="DynamoDB createdAt (Unix seconds)",
    )
    updated_at_sec: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        index=True,
        comment="DynamoDB updatedAt (Unix seconds)",
    )
    last_status_updated_at: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        comment="Unix seconds",
    )
    channels: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
        comment="List of channel strings (push, in_app, etc.)",
    )
    save: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        default=False,
    )
    is_read: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        default=False,
        index=True,
    )
    content: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    rendered_content: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    entity_type: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        index=True,
        default="notification",
    )
    event_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    template_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    error_message: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    retry_count: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        default=0,
    )
    delivery_attempts: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
        comment="List of delivery attempt dicts",
    )


class Alert(Base):
    """
    Canonical alert table — customer-agnostic shape, populated from whichever
    external source a tenant is wired to (e.g. a client's alert API).

    No tenant_id column: each tenant deployment runs against its own
    Postgres schema (DATABASE_SCHEMA / search_path), matching the Session
    and Notification tables rather than the shared identity tables
    (users, tenants) — this table only ever holds one tenant's rows.
    """

    __tablename__ = "alerts"

    external_ref: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False,
        index=True,
        comment="Source system's own alert id (J&J's content_id)",
    )
    rep_user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Resolved internal user id (users.id, as string) that owns this alert",
    )
    external_rep_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Source system's raw rep identifier, kept for audit/support only — never the join key",
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        index=True,
        comment=(
            "pending | approved | declined | synced | sync_failed — canonical "
            "Harness status. The source system's own status (e.g. J&J's "
            "pending/approved/declined/sent_to_crm) is translated at the "
            "ingestion/reconciliation boundary and never stored verbatim."
        ),
    )
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    body: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    alert_type: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        index=True,
        comment="Generic alert category (e.g. J&J's signal_type)",
    )
    entity_type: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
        comment="'account' | 'hcp' — what the source system's entity id refers to",
    )
    session_ids: Mapped[Optional[list]] = mapped_column(
        PgArray(String),
        nullable=True,
        comment="Originating session id(s) this alert traces back to — powers the session-history join",
    )
    attributes: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Source-specific fields with no canonical column (e.g. J&J's clienta_id, persona, brand, selling_division, territories)",
    )
    raw_payload: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Original source record, untouched — for debugging and reprocessing",
    )
    account_name: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
        comment="Not in the AIDA contract today — null until the source provides it",
    )
    hcp_name: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
        comment="Not in the AIDA contract today — null until the source provides it",
    )
    expiry_date: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Not in the AIDA contract today — null until the source provides it",
    )
    reason_for_alert: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Not in the AIDA contract today — null until confirmed distinct from title/body",
    )
    source_created_at: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
        comment="Source system's own created timestamp (distinct from this row's created_at, which is ingestion time)",
    )
    decided_at: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    decision_reason: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Plain string sent on to the source system's decision writeback, regardless of any FE preset UI",
    )
    decided_by: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Resolved internal user id of whoever made the decision",
    )
    sync_strategy_id: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Which Sync Strategy handled (or will handle) this alert's decision sync",
    )
    synced_at: Mapped[Optional[sa.DateTime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    sync_error: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    __table_args__ = (Index("ix_alerts_rep_user_status", "rep_user_id", "status"),)
