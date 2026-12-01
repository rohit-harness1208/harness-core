"""The agent harness's tables: the adaptive tool store's event log.

One log per scope (tenant plus user, or the tenant alone: ``user_key`` is ``*``
then, so a unique key never meets a NULL). ``adaptive_tool_events`` is the
append-only, hash-chained source of truth; ``adaptive_tool_heads`` is the
compare-and-swap anchor of each log (last sequence number and hash, catalog
version) and says which sequence the fold cache was built from;
``adaptive_tool_records`` is that materialized fold, one row per tool name,
rebuilt from the log whenever it disagrees with the head.
"""

from __future__ import annotations

from typing import Optional

from sqlalchemy import (
    BigInteger,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.database.base import Base


class AdaptiveToolEvent(Base):
    """One stored event of a scope's log. ``body_json`` is the exact text the
    hash covers; rows are never updated."""

    __tablename__ = "adaptive_tool_events"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_key", "seq", name="uq_adaptive_event_seq"),
        UniqueConstraint(
            "tenant_id", "user_key", "event_id", name="uq_adaptive_event_id"
        ),
        Index("ix_adaptive_event_type", "tenant_id", "user_key", "type", "seq"),
    )

    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_key: Mapped[str] = mapped_column(String(128), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    event_id: Mapped[str] = mapped_column(String(256), nullable=False)
    ts_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    run_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    principal: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    actor_json: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    body_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    hash: Mapped[str] = mapped_column(String(64), nullable=False)
    v: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    key_id: Mapped[str] = mapped_column(
        String(64), nullable=False, default="", server_default=""
    )
    mac: Mapped[str] = mapped_column(
        String(256), nullable=False, default="", server_default=""
    )


class AdaptiveToolHead(Base):
    """The head of one scope's log: the row writers lock and compare-and-swap."""

    __tablename__ = "adaptive_tool_heads"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_key", name="uq_adaptive_head_scope"),
    )

    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_key: Mapped[str] = mapped_column(String(128), nullable=False)
    last_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    catalog_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=-1)
    cache_digest: Mapped[str] = mapped_column(String(64), nullable=False, default="")


class AdaptiveToolRecord(Base):
    """The folded record of one tool name (derived: the log is the truth)."""

    __tablename__ = "adaptive_tool_records"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id", "user_key", "name", name="uq_adaptive_record_name"
        ),
    )

    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_key: Mapped[str] = mapped_column(String(128), nullable=False)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    record_json: Mapped[str] = mapped_column(Text, nullable=False)


class AdaptiveApprovalEvent(Base):
    """One entry of an approval's append-only, hash-chained stream (the truth)."""

    __tablename__ = "adaptive_approval_events"
    __table_args__ = (
        UniqueConstraint("approval_id", "seq", name="uq_adaptive_approval_event_seq"),
    )

    approval_id: Mapped[str] = mapped_column(String(256), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    ts_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    body_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    hash: Mapped[str] = mapped_column(String(64), nullable=False)


class AdaptiveApproval(Base):
    """The folded state of one approval (derived from its stream; one row per
    approval, locked by writers). At most one live request per tenant, tool,
    hash and author."""

    __tablename__ = "adaptive_approvals"
    __table_args__ = (
        UniqueConstraint("approval_id", name="uq_adaptive_approval_id"),
        Index("ix_adaptive_approval_tenant_state", "tenant_id", "state"),
        Index("ix_adaptive_approval_version", "tenant_id", "tool", "version_hash"),
        Index(
            "uq_adaptive_approval_live",
            "tenant_id",
            "tool",
            "version_hash",
            "author",
            unique=True,
            postgresql_where=text("state = 'pending'"),
            sqlite_where=text("state = 'pending'"),
        ),
    )

    approval_id: Mapped[str] = mapped_column(String(256), nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    author: Mapped[str] = mapped_column(String(128), nullable=False)
    tool: Mapped[str] = mapped_column(String(64), nullable=False)
    version_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    record_json: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    last_seq: Mapped[int] = mapped_column(Integer, nullable=False)
    last_hash: Mapped[str] = mapped_column(String(64), nullable=False)


class AdaptiveWriteEvent(Base):
    """One entry of a write call's append-only, hash-chained stream (the truth)."""

    __tablename__ = "adaptive_write_events"
    __table_args__ = (
        UniqueConstraint("call_id", "seq", name="uq_adaptive_write_event_seq"),
    )

    call_id: Mapped[str] = mapped_column(String(256), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    ts_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    body_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    hash: Mapped[str] = mapped_column(String(64), nullable=False)


class AdaptiveWriteCall(Base):
    """The folded state of one write call. The partial unique index is the
    cross-process guarantee: at most one unsettled write per request hash."""

    __tablename__ = "adaptive_write_calls"
    __table_args__ = (
        UniqueConstraint("call_id", name="uq_adaptive_write_call_id"),
        Index("ix_adaptive_write_request", "request_hash"),
        Index("ix_adaptive_write_outcome", "outcome", "updated_ms"),
        Index(
            "uq_adaptive_write_unsettled",
            "request_hash",
            unique=True,
            postgresql_where=text("outcome IN ('accepted', 'may_have_applied')"),
            sqlite_where=text("outcome IN ('accepted', 'may_have_applied')"),
        ),
    )

    call_id: Mapped[str] = mapped_column(String(256), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(24), nullable=False)
    basis: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence: Mapped[str] = mapped_column(Text, nullable=False)
    pending_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    last_seq: Mapped[int] = mapped_column(Integer, nullable=False)
    last_hash: Mapped[str] = mapped_column(String(64), nullable=False)


class AdaptiveOboEvent(Base):
    """One entry of an on-behalf-of stream (the truth): a grant tree, a custody
    record, a tenant registration or a consent request. Append-only,
    hash-chained, and sealed with a keyed MAC when a key ring is configured."""

    __tablename__ = "adaptive_obo_events"
    __table_args__ = (
        UniqueConstraint(
            "stream_kind", "stream_key", "seq", name="uq_adaptive_obo_event_seq"
        ),
    )

    stream_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    stream_key: Mapped[str] = mapped_column(String(256), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    ts_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    body_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    hash: Mapped[str] = mapped_column(String(64), nullable=False)
    key_id: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    mac: Mapped[str] = mapped_column(String(128), nullable=False, default="")


class AdaptiveOboStream(Base):
    """The folded head of one OBO stream: owner, state and the last sequence
    and hash (derived data: the stream is the truth, a wrong row is repaired)."""

    __tablename__ = "adaptive_obo_streams"
    __table_args__ = (
        UniqueConstraint("stream_kind", "stream_key", name="uq_adaptive_obo_stream"),
        Index(
            "ix_adaptive_obo_owner",
            "stream_kind",
            "tenant_id",
            "user_id",
            "connector",
        ),
        Index("ix_adaptive_obo_state", "stream_kind", "tenant_id", "state"),
    )

    stream_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    stream_key: Mapped[str] = mapped_column(String(256), nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    connector: Mapped[str] = mapped_column(String(256), nullable=False)
    state: Mapped[str] = mapped_column(String(24), nullable=False)
    last_seq: Mapped[int] = mapped_column(Integer, nullable=False)
    last_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
