"""Chat and voice sessions, their runs, feedback and user preferences."""

from __future__ import annotations

import uuid
from typing import List, Optional

import sqlalchemy as sa
from sqlalchemy import (
    BigInteger,
    Boolean,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from control_plane.database.base import Base, BusinessKeyBase


class Session(BusinessKeyBase):
    """
    Session table (from dev-<tenant>-harness-Sessions).

    Primary key is session_id (DynamoDB sessionId). When a session is deleted,
    runs are deleted via FK CASCADE.
    """

    __tablename__ = "sessions"

    session_id: Mapped[str] = mapped_column(
        String(255),
        primary_key=True,
        nullable=False,
        comment="Business key from DynamoDB (sessionId)",
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        index=True,
        comment="Cognito user sub (userId)",
    )
    session_type: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        index=True,
        comment="text | voice | post_call",
    )
    session_title: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
        comment="Display title",
    )
    first_query: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="First user message",
    )
    provider_user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    call_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    message_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    conversation_turns: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    deleted_at_ms: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        comment="Soft delete timestamp (ms)",
    )
    conversation_summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    raw_conversation_summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    actionable_items: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Array or structure of actionable items",
    )
    ae_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    pc_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    # completeResponse fields stored as columns (no complete_response JSONB to avoid duplication)
    confidential_competitor_information_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    meeting_duration_minutes: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )
    meeting_format: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )
    off_label_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    phrases_to_redact: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Array of phrases to redact (from completeResponse)",
    )
    pii_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    compliance_flags: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="8-flag compliance object (potential_adverse_event, potential_pii, etc.)",
    )
    compliance_violations: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Array of {guardrail, potential_violation, flagged_content[]} objects",
    )
    device_metadata: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    # Single source for HCP(s); each item has hcp_mdm_id, hcp_site_id, hcp_corp_id, hcp_name, hcp_specialty
    hcps: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    mode_of_interaction: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )
    original_session_type: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    tam_user_id_provided: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    is_title_generated: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
    )
    # Single source for log rating (actionability, customer_cues, facts_quantifiable, feedback, insight_level, score, strategy)
    log_rating: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    # Post-call AI insight quality score (score, insight_level, facts_quantifiable, customer_cues, strategy, actionability, feedback)
    insight: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )
    # Post-call prompt variant name used for this session (e.g.
    # post_call_lung_full_free_flow, post_call_bladder, post_call_heme).
    # Drives the "Open-Ended Prompt" vs "Standard prompt" cohort split on
    # the ClientA compliance dashboard.
    prompt_variant: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment=(
            "Prompt variant used for this session (e.g. post_call_lung_full_free_flow)"
        ),
    )
    meeting_date: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    meeting_start_time: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    meeting_end_time: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    meeting_start_time_utc: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )
    meeting_end_time_utc: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )
    meeting_timezone: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )
    meeting_location: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )
    post_call_crm_logging_status: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    ae_reference_number: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    pc_reference_number: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    # Brands discussed in the call
    brands: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
        comment="List of brand names discussed (from conversation summary)",
    )
    post_call_discussion_classifications: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
        comment="Per-product MSL CRM discussion classification values",
    )
    msl_insights: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="MSL medical or scientific insights extracted from the post-call summary",
    )
    source: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Source of the session (polaris_hq or main_app)",
    )
    pin_flag: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=sa.false(),
        comment="Pinned to the top of the chat history list",
    )
    submission_status: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
        comment="processing | submitted | unsubmitted (NULL = never tracked)",
    )
    submission_status_updated_at_ms: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        comment="When submission_status was last written (ms since epoch)",
    )

    # Cascade: deleting a session deletes its runs and feedbacks
    runs: Mapped[List["Run"]] = relationship(
        "Run",
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    feedbacks: Mapped[List["Feedback"]] = relationship(
        "Feedback",
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Session(session_id={self.session_id!r})>"


class Run(BusinessKeyBase):
    """
    Run table (from dev-<tenant>-harness-Runs).

    Primary key is (session_id, run_id). session_id FK to sessions.session_id
    with ON DELETE CASCADE.
    """

    __tablename__ = "runs"

    session_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        primary_key=True,
        nullable=False,
        comment="Session business key (sessionId); compound with run_id",
    )
    run_id: Mapped[str] = mapped_column(
        String(255),
        primary_key=True,
        nullable=False,
        index=True,
        comment="Run ID (unique within session); compound with session_id",
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        index=True,
    )
    version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )
    status: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
    )
    external_voice_tool_call_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    session_duration: Mapped[Optional[float]] = mapped_column(
        Numeric(20, 6),
        nullable=True,
    )
    data: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="messages, run_type, call_id, summary_upto_this_run, status",
    )
    device_metadata: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
    )

    # Relationship
    session: Mapped["Session"] = relationship(
        "Session",
        back_populates="runs",
    )

    def __repr__(self) -> str:
        return f"<Run(session_id={self.session_id!r}, run_id={self.run_id!r})>"


class Feedback(Base):
    """
    Feedback table (from dev-<tenant>-harness-Feedbacks).

    FK to sessions.session_id with CASCADE delete.
    Uses inherited UUID `id` from Base as primary key.
    """

    __tablename__ = "feedbacks"

    session_id: Mapped[str] = mapped_column(
        String(255),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Session business key (sessionId)",
    )
    user_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Cognito user sub",
    )
    message_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        index=True,
        comment="Message ID within session (optional)",
    )
    sentiment: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        comment="POSITIVE or NEGATIVE",
    )
    comment: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="User comment on feedback",
    )
    message: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Message content (when message_id not provided)",
    )
    created_at_ms: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        index=True,
        comment="Creation timestamp (ms since epoch)",
    )

    # Relationship
    session: Mapped["Session"] = relationship(
        "Session",
        back_populates="feedbacks",
    )


class UserPreference(Base):
    """
    User preferences table (from dev-<tenant>-harness-UserPreferences).

    DynamoDB PK: userId. One row per user. Stores notification preferences and SNS endpoints.
    """

    __tablename__ = "user_preferences"

    user_id: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
        comment="Business key (userId)",
    )
    created_at_ms: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        comment="DynamoDB createdAt (ms since epoch)",
    )
    updated_at_ms: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
        index=True,
        comment="DynamoDB updatedAt (ms since epoch)",
    )
    notifications: Mapped[Optional[dict]] = mapped_column(
        JSONB,
        nullable=True,
        comment="push.deviceTokens, push.snsEndpoints, etc.",
    )
    push_notification_enabled: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        index=True,
        comment="pushNotificationEnabled",
    )


class SessionExtract(Base):
    """
    Per-session structured extract of a post-call conversation (1:1 with
    sessions.session_id, soft relation). Matches migration d8b3e6f1a2c4; the
    table was read and written by raw SQL only until now.
    """

    __tablename__ = "session_extracts"
    __table_args__ = (
        UniqueConstraint("session_id", name="uq_session_extracts_session_id"),
        Index("ix_session_extracts_provider_user", "provider_user_id"),
        Index("ix_session_extracts_tenant", "tenant_id"),
        Index("ix_session_extracts_payload", "payload", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
        nullable=False,
    )
    session_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="Business key — 1:1 with sessions.session_id (soft relation).",
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Session's user (mirrors sessions.user_id).",
    )
    provider_user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="The rep (mirrors sessions.provider_user_id).",
    )
    tenant_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Tenant (mirrors sessions.tenant_id).",
    )
    payload: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        server_default=sa.text("'{}'::jsonb"),
        comment="Freeform structured extract (call / hcps[] / products[] / summary).",
    )
