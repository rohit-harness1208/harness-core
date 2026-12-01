"""
HCP structured data domain models.

These tables now live in the default `public` Postgres schema. A few structured
tables are renamed to avoid collisions with existing application-domain tables
that also live in `public`. Data is loaded from denormalized CSVs, so FK
columns are nullable to allow partial / out-of-order loading.

Copied from ``libs/database/hcp_structured_models.py``. Changes: the classes
are mapped on ``ClientDataBase``, a copy of ``BusinessKeyBase`` (same
``created_at`` / ``updated_at`` columns and helpers) with a metadata of its
own: the old classes stay on the shared Harness metadata while the old app runs
and are imported in the same process (old client code), so the same tables
cannot be defined there twice; migrations keep reading the old ones. These are
client tables (the data plane, later), not Harness tables. The schema is
``database.schema_name`` from settings (``DATABASE_SCHEMA``), else ``public``,
read at import as before.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Numeric,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from control_plane.config import get_settings


class ClientDataBase(DeclarativeBase):
    """``BusinessKeyBase`` (``control_plane.database.base``) on its own metadata."""

    metadata = MetaData()

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def dict(self) -> dict[str, Any]:
        """Convert model instance to dictionary."""
        return {
            column.name: getattr(self, column.name) for column in self.__table__.columns
        }

    def __repr__(self) -> str:
        """String representation (subclasses may override for better keys)."""
        return f"<{self.__class__.__name__}>"


BusinessKeyBase = ClientDataBase

HCP_SCHEMA = get_settings().database.schema_name or "public"
FIELD_HCP_ALIGNMENT_TABLE = "field_hcp_alignment"


class Product(BusinessKeyBase):
    __tablename__ = "product"
    __table_args__ = {"schema": HCP_SCHEMA}

    product_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    product_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    brand_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    product_family: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    therapy_area: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    competitor_flag: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)


class PayerAccess(BusinessKeyBase):
    __tablename__ = "payer_access"
    __table_args__ = {"schema": HCP_SCHEMA}

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        primary_key=True,
        nullable=False,
    )
    mco_id: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    geography_type: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    state: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    gne_product: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    comp_product: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    book_of_business: Mapped[str] = mapped_column(
        Text, primary_key=True, nullable=False
    )
    data_month: Mapped[str] = mapped_column(Text, primary_key=True, nullable=False)
    mco_name: Mapped[str] = mapped_column(Text, nullable=False)
    payer_category: Mapped[str] = mapped_column(Text, nullable=False)
    indication: Mapped[str] = mapped_column(Text, nullable=False)
    access_position: Mapped[str] = mapped_column(Text, nullable=False)
    gne_coverage: Mapped[str] = mapped_column(Text, nullable=False)
    comp_coverage: Mapped[str] = mapped_column(Text, nullable=False)
    benefit_type: Mapped[str] = mapped_column(Text, nullable=False)
    lives_pct: Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 2), nullable=True)


class Specialization(BusinessKeyBase):
    __tablename__ = "specialization"
    __table_args__ = {"schema": HCP_SCHEMA}

    specialization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    specialization_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    specialization_group: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class Site(BusinessKeyBase):
    __tablename__ = "site"
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "persona_id"],
            ["personas.tenant_id", "personas.id"],
            name="fk_site_tenant_persona",
        ),
        {"schema": HCP_SCHEMA},
    )

    site_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    persona_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), nullable=True, index=True
    )
    source_site_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_corp_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Self-referencing FK for parent site hierarchy
    parent_site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    is_corporate_parent: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    site_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    site_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    site_sub_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address_line_1: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address_line_2: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    city: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    state: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    postal_code: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    latitude: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    longitude: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    ecosystem_code: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ecosystem_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    account_priority: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HCP(BusinessKeyBase):
    __tablename__ = "hcp"
    __mapper_args__ = {"eager_defaults": False}
    __table_args__ = (
        ForeignKeyConstraint(
            ["tenant_id", "persona_id"],
            ["personas.tenant_id", "personas.id"],
            name="fk_hcp_tenant_persona",
        ),
        {"schema": HCP_SCHEMA},
    )

    hcp_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    source_hcp_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    persona_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), nullable=True, index=True
    )
    npi_number: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    full_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    first_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    primary_specialty: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    secondary_specialty: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hcp_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hcp_sub_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    years_in_practice: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    gender: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ecosystem_code: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ecosystem_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    kaiser_exclusion_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )
    pdr_opt_out_flag: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    do_not_call_flag: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    commercial_fieldteam_target: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    commercial_npp_target: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address_line_1: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address_line_2: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    city: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    state: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    postal_code: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    latitude: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    longitude: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    phone_number: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )


class HCPSpecializationMap(BusinessKeyBase):
    __tablename__ = "hcp_specialization_map"
    __table_args__ = {"schema": HCP_SCHEMA}

    hcp_specialization_map_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    specialization_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.specialization.specialization_id"),
        nullable=True,
    )
    is_primary: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)


class HCPAffiliation(BusinessKeyBase):
    __tablename__ = "hcp_affiliation"
    __table_args__ = {"schema": HCP_SCHEMA}

    hcp_affiliation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    affiliation_level: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_primary: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    is_parent_affiliation: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )
    relationship_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HCPAlignment(BusinessKeyBase):
    __tablename__ = FIELD_HCP_ALIGNMENT_TABLE
    __mapper_args__ = {"eager_defaults": False}
    __table_args__ = {"schema": HCP_SCHEMA}

    alignment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=True, index=True
    )
    product_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.product.product_id"),
        nullable=True,
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    territory_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    priority_tier: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hcp_persona_segment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    top_1_driver: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    top_2_driver: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    top_1_barrier: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    top_2_barrier: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    next_best_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    field_npp_indicator: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    target_site_flag: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    commercial_fieldteam_target: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )
    commercial_npp_target: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )
    is_current: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # v2 columns
    # server_default=text("NULL") on every field below: none of these have ever
    # had a matching migration for every tenant (same issue as HCP.email/
    # phone_number), so the ORM must not force them into INSERT/RETURNING for
    # a tenant whose table doesn't have them.
    overlay_terr_emp_wwid: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    alignment_efftv_dt: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, server_default=text("NULL")
    )
    alignment_end_dt: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, server_default=text("NULL")
    )
    alignment_via: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    ama_pdrp_flag: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    ama_pdrp_efftv_dt: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, server_default=text("NULL")
    )
    ama_no_contact_flag: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    jet_universe: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    dep_flag: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True, server_default=text("NULL")
    )
    sales_direction: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    # Rep's ONC selling-division code (SO/SU/OL/OH/OI/OW/OK/ON) from ODP
    # engagement selldiv_cd. Matched as '250-'||code against an alert's
    # grps_to_shr share list to gate hcp_nba_alerts visibility.
    selling_division_code: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_1: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_2: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_3: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_4: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_5: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_6: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_7: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_8: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_9: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    rtng_10: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    jj_insgtrsn: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    jj_mtrc1: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    jj_mtrc2: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    jj_mtrc3: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, server_default=text("NULL")
    )
    processing_dt: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, server_default=text("NULL")
    )


class HCPMetric(BusinessKeyBase):
    __tablename__ = "hcp_metrics"
    __table_args__ = {"schema": HCP_SCHEMA}

    hcp_metric_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    # Both FKs nullable: rows may be HCP-level (no site_id) or site-level (no hcp_id)
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    product_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.product.product_id"),
        nullable=True,
    )
    metric_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metric_value: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    metric_unit: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    diagnosis_group: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    snapshot_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)


class SiteMetric(BusinessKeyBase):
    __tablename__ = "site_metrics"
    __table_args__ = {"schema": HCP_SCHEMA}

    site_metric_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    product_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.product.product_id"),
        nullable=True,
    )
    snapshot_month: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    product_qty: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    monthly_product_share: Mapped[Optional[Decimal]] = mapped_column(
        Numeric, nullable=True
    )
    monthly_adv_therapy_share: Mapped[Optional[Decimal]] = mapped_column(
        Numeric, nullable=True
    )
    metric_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metric_text_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metric_numeric_value: Mapped[Optional[Decimal]] = mapped_column(
        Numeric, nullable=True
    )


class HCPInteraction(BusinessKeyBase):
    __tablename__ = "hcp_interactions"
    __table_args__ = {"schema": HCP_SCHEMA}

    interaction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    source_interaction_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_hcp_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_persona_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_persona_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_product_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_ecosystem_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=True, index=True
    )
    product_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.product.product_id"),
        nullable=True,
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    alignment_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.{FIELD_HCP_ALIGNMENT_TABLE}.alignment_id"),
        nullable=True,
    )
    interaction_ts: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    interaction_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    topic: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    aggregated_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    insight_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_system: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HCPPublication(BusinessKeyBase):
    __tablename__ = "hcp_publication"
    __table_args__ = {"schema": HCP_SCHEMA}

    hcp_publication_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    publication_id_external: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    journal_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    topic: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pub_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_verified_by_hcp: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    is_clinical_trial: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    nct_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_sponsor: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_phase: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trial_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_coauthors: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)


class HCPFocusArea(BusinessKeyBase):
    __tablename__ = "hcp_focus_area"
    __table_args__ = (
        Index("ix_hcp_focus_area_tenant_hcp", "tenant_id", "hcp_id"),
        Index("ix_hcp_focus_area_source_hcp", "tenant_id", "source_hcp_id"),
        Index(
            "ux_hcp_focus_area_source_dedupe",
            "tenant_id",
            "source_hcp_id",
            text("COALESCE(se_id, '')"),
            "focus_name",
            unique=True,
        ),
        {"schema": HCP_SCHEMA},
    )

    hcp_focus_area_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    source_hcp_id: Mapped[str] = mapped_column(Text, nullable=False)
    npi_number: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    se_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    focus_name: Mapped[str] = mapped_column(Text, nullable=False)
    source_system: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HCPMedicalEvent(BusinessKeyBase):
    __tablename__ = "hcp_medical_event"
    __table_args__ = (
        Index("ix_hcp_medical_event_tenant_hcp", "tenant_id", "hcp_id"),
        Index("ix_hcp_medical_event_source_hcp", "tenant_id", "source_hcp_id"),
        Index("ix_hcp_medical_event_source_event", "tenant_id", "source_event_id"),
        Index(
            "ux_hcp_medical_event_source_dedupe",
            "tenant_id",
            "source_hcp_id",
            "source_event_id",
            text("COALESCE(se_id, '')"),
            text("COALESCE(position, '')"),
            text("COALESCE(talk_title, '')"),
            text("COALESCE(talk_title_translation, '')"),
            unique=True,
        ),
        {"schema": HCP_SCHEMA},
    )

    hcp_medical_event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    source_hcp_id: Mapped[str] = mapped_column(Text, nullable=False)
    npi_number: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    se_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    position: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    talk_title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    talk_title_translation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_event_id: Mapped[str] = mapped_column(Text, nullable=False)
    event_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    event_start_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    event_end_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    event_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    event_country: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    event_city: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_system: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class HCPNBAAlert(BusinessKeyBase):
    __tablename__ = "hcp_nba_alerts"
    __table_args__ = {"schema": HCP_SCHEMA}

    alert_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, nullable=False
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tenants.id"), nullable=False, index=True
    )
    source_hcp_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_site_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_persona_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_product_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    hcp_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.hcp.hcp_id"), nullable=True
    )
    site_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey(f"{HCP_SCHEMA}.site.site_id"), nullable=True
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=True, index=True
    )
    product_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(f"{HCP_SCHEMA}.product.product_id"),
        nullable=True,
    )
    alert_program_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    action_taken: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    channel: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    dismissed_reasons: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reason_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    published_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Trigger/suggestion feed columns (metric_source='jet_triggers'). Present in
    # the live schema; declared here + created by the guarded migration so a
    # from-scratch Alembic build matches production.
    source_alert_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    call_objective: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_urgent: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    priority: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    score: Mapped[Optional[Decimal]] = mapped_column(Numeric, nullable=True)
    expiry_date: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    metric_source: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    attributes: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
