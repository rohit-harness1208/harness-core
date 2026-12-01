"""Mappings from Harness entities to external CRM ids, and the CRM call log."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

import sqlalchemy as sa
from sqlalchemy import (
    UUID,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from control_plane.database.base import Base


class ExternalCrmMapping(Base):
    """
    External CRM Mapping table (migrated from DynamoDB dev-<tenant>-harness-External-CRM-Mapping).

    Maps acme entities (TAM, HCP, HCO, SITE, etc.) to external CRM provider IDs.
    Used for Crm CRM integration and other external systems.

    DynamoDB schema had composite PK: id = "type#acme_id"
    In SQL, the unique constraint is (type, acme_id, provider) — one mapping
    row per entity, including TAM_TERRITORY: a rep with several Salesforce
    UserTerritory2Association rows is intentionally collapsed to ONE cached
    territory for now (see revert_tam_terr_001 migration).
    """

    __tablename__ = "external_crm_mappings"

    type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Entity type (TAM, HCP, HCO, SITE, TAM_TERRITORY, TAM_CALL_RECORD_TYPE_PROFILE, etc.)",
    )
    acme_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="acme entity ID (unix_id, mdm_id, corp_id, site_id, etc.)",
    )
    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="External CRM provider (e.g. 'crm-salesforce')",
    )
    provider_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="External CRM provider entity ID",
    )
    provider_value: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        comment="External CRM provider value (often same as provider_id)",
    )
    provider_name: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
        comment="External CRM provider entity name (for HCP, HCO, SITE, TAM_TERRITORY)",
    )
    tenant: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Tenant ID (e.g. '<tenant>')",
    )

    __table_args__ = (
        # Unique constraint for lookup: one mapping per (type, acme_id, provider).
        UniqueConstraint(
            "type",
            "acme_id",
            "provider",
            name="uq_external_crm_mappings_type_acme_provider",
        ),
        # Composite index for common query pattern: lookup by provider_id and type
        Index("ix_external_crm_mappings_provider_id_type", "provider_id", "type"),
        # Composite index for querying by tenant and type
        Index("ix_external_crm_mappings_tenant_type", "tenant", "type"),
    )


class CrmCallRecord(Base):
    """
    System-of-record log for CRM (Crm / ExternalWriter) calls: one outbound row
    per (tenant, provider, session_id), one inbound row per (tenant, provider,
    external_call_id). Matches migration c7a1f4d2e9b6; the table is read and
    written by raw SQL (``features/call_logging/repositories/crm_call_records``).
    """

    __tablename__ = "crm_call_records"
    __table_args__ = (
        Index(
            "uq_crm_call_records_session",
            "tenant",
            "provider",
            "session_id",
            unique=True,
            postgresql_where=sa.text(
                "session_id IS NOT NULL AND direction = 'outbound'"
            ),
        ),
        Index(
            "uq_crm_call_records_external",
            "tenant",
            "provider",
            "external_call_id",
            unique=True,
            postgresql_where=sa.text(
                "external_call_id IS NOT NULL AND direction = 'inbound'"
            ),
        ),
        Index("ix_crm_call_records_session_id", "session_id"),
        Index("ix_crm_call_records_external_call_id", "external_call_id"),
        Index("ix_crm_call_records_tenant_provider", "tenant", "provider"),
        Index(
            "ix_crm_call_records_planned_lookup",
            "tenant",
            "provider",
            "provider_user_id",
            "status",
            "call_datetime",
        ),
        Index("ix_crm_call_records_metadata", "crm_metadata", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
        nullable=False,
    )
    tenant: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="Tenant ID (matches external_crm_mappings.tenant).",
    )
    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        comment="External CRM provider ('crm-salesforce' | 'ExternalWriter').",
    )
    direction: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        comment="'outbound' (we wrote it) | 'inbound' (synced read).",
    )
    session_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Harness session that produced this call — business key for "
        "outbound rows; NULL for inbound read-sync.",
    )
    external_call_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="CRM Call2_vod__c Id (primary/parent for multi-HCP submits) — "
        "business key for inbound rows; NULL until the CRM returns it.",
    )
    provider_user_id: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        # Migration c7a1f4d2e9b6 also names the second client here; left out so
        # that client's name does not ship in the other client's image
        # (scripts/tenants/*.json excluded_keywords).
        comment="Rep's provider-side user id (ClientA id / unix id) — the "
        "session's providerUserId. Distinct from owner_external_id (the CRM "
        "internal User Id, e.g. Crm 005…, kept in crm_metadata).",
    )
    status: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Our lifecycle enum: DRAFT | PROCESSING | SAVED | SUBMITTED | "
        "PLANNED | FAILED (raw CRM status kept in crm_metadata.crm_status).",
    )
    call_datetime: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="The call's scheduled/logged datetime (Call_Datetime_vod__c). "
        "Promoted to a real column for date-window pulls (e.g. a rep's "
        "planned calls around 'now'); the readable copy stays in crm_metadata.",
    )
    s3_bucket: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
        comment="Bucket holding the request/response bodies.",
    )
    request_s3_key: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Outbound only: verbatim, checksummed request bytes (the full "
        "composite/signal we sent).",
    )
    response_s3_key: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Outbound: CRM response. Inbound: the read call graph "
        "({call, details, key_messages, discussion}).",
    )
    payload_bytes: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Size of the stored body, so callers can gauge it without an S3 GET.",
    )
    crm_metadata: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
        server_default=sa.text("'{}'::jsonb"),
        comment="Dynamic string->string map: session scalars "
        "(owner_external_id, territory, checksum, http_status, ...) plus a "
        "compact HCP summary (hcp_count, account_ids, hcp_names, call_ids).",
    )
    synced_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="Inbound only: when the read-back sync last refreshed this row.",
    )
