from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select

from libs.database.hcp_structured_models import (
    HCP,
    HCPAffiliation,
    HCPInteraction,
    HCPMetric,
    Product,
    Site,
    SiteMetric,
)
from libs.database.sync_models import Persona
from libs.database.sync_session import SyncSessionLocal
from libs.database.tenant_repository import get_tenant_id_by_name


def _escape_like_term(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def _to_dict(obj) -> dict[str, Any]:
    result = {}
    for col in obj.__table__.columns:
        val = getattr(obj, col.name)
        if isinstance(val, uuid.UUID):
            val = str(val)
        elif isinstance(val, (datetime, date)):
            val = val.isoformat()
        elif isinstance(val, Decimal):
            val = float(val)
        result[col.name] = val
    return result


def get_site_by_source_id(source_site_id: str, tenant_id: str) -> dict[str, Any] | None:
    if not source_site_id or not tenant_id:
        return None

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return None

    session = SyncSessionLocal()
    try:
        stmt = select(Site).where(
            Site.source_site_id == source_site_id,
            Site.tenant_id == tenant_uuid,
        )
        result = session.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_dict(row) if row else None
    finally:
        session.close()


def get_site_affiliations(site_id: str) -> list[dict[str, Any]]:
    if not site_id:
        return []

    session = SyncSessionLocal()
    try:
        stmt = select(HCPAffiliation).where(
            HCPAffiliation.site_id == uuid.UUID(site_id)
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_hcps_by_ids(hcp_ids: list[str], tenant_id: str) -> list[dict[str, Any]]:
    if not hcp_ids or not tenant_id:
        return []

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return []

    session = SyncSessionLocal()
    try:
        uuid_list = [uuid.UUID(hid) for hid in hcp_ids]
        stmt = select(HCP).where(
            HCP.hcp_id.in_(uuid_list),
            HCP.tenant_id == tenant_uuid,
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_site_metrics(site_id: str) -> list[dict[str, Any]]:
    if not site_id:
        return []

    session = SyncSessionLocal()
    try:
        stmt = (
            select(SiteMetric)
            .where(
                SiteMetric.site_id == uuid.UUID(site_id),
                SiteMetric.metric_name.is_(None),
            )
            .order_by(SiteMetric.snapshot_month.desc())
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_site_attribute_metrics(site_id: str) -> list[dict[str, Any]]:
    if not site_id:
        return []

    session = SyncSessionLocal()
    try:
        stmt = (
            select(SiteMetric)
            .where(
                SiteMetric.site_id == uuid.UUID(site_id),
                SiteMetric.metric_name.is_not(None),
            )
            .order_by(SiteMetric.metric_name.asc())
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_site_static_metrics(site_id: str) -> list[dict[str, Any]]:
    if not site_id:
        return []

    session = SyncSessionLocal()
    try:
        stmt = select(HCPMetric).where(
            HCPMetric.site_id == uuid.UUID(site_id),
            HCPMetric.hcp_id.is_(None),
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_parent_site(parent_site_id: str) -> dict[str, Any] | None:
    if not parent_site_id:
        return None

    session = SyncSessionLocal()
    try:
        stmt = select(Site).where(Site.site_id == uuid.UUID(parent_site_id))
        result = session.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_dict(row) if row else None
    finally:
        session.close()


def get_all_products(tenant_id: str) -> list[dict[str, Any]]:
    if not tenant_id:
        return []

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return []

    session = SyncSessionLocal()
    try:
        stmt = select(Product).where(Product.tenant_id == tenant_uuid)
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()


def get_persona_by_id(persona_id: str, tenant_id: str) -> dict[str, Any] | None:
    if not persona_id or not tenant_id:
        return None

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return None

    session = SyncSessionLocal()
    try:
        stmt = select(Persona).where(
            Persona.id == uuid.UUID(persona_id),
            Persona.tenant_id == tenant_uuid,
        )
        result = session.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_dict(row) if row else None
    finally:
        session.close()


def get_product_by_id(product_id: str, tenant_id: str) -> dict[str, Any] | None:
    if not product_id or not tenant_id:
        return None

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return None

    session = SyncSessionLocal()
    try:
        stmt = select(Product).where(
            Product.product_id == uuid.UUID(product_id),
            Product.tenant_id == tenant_uuid,
        )
        result = session.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_dict(row) if row else None
    finally:
        session.close()


def match_site_names(names: list[str], tenant_id: str) -> list[str]:
    if not names or not tenant_id:
        return []

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return []

    session = SyncSessionLocal()
    try:
        matched: list[str] = []
        seen: set[str] = set()
        for name in names:
            search_name = (name or "").strip()
            if not search_name:
                continue
            search_pattern = f"%{_escape_like_term(search_name)}%"
            stmt = (
                select(Site.source_site_id)
                .where(
                    Site.tenant_id == tenant_uuid,
                    Site.site_name.ilike(search_pattern, escape="\\"),
                )
                .limit(3)
            )
            rows = session.execute(stmt).scalars().all()
            for sid in rows:
                if sid and sid not in seen:
                    seen.add(sid)
                    matched.append(sid)
        return matched
    finally:
        session.close()


def get_interactions_for_hcps(
    hcp_ids: list[str], limit: int = 10
) -> list[dict[str, Any]]:
    if not hcp_ids:
        return []

    session = SyncSessionLocal()
    try:
        uuid_list = [uuid.UUID(hid) for hid in hcp_ids]
        stmt = (
            select(HCPInteraction)
            .where(HCPInteraction.hcp_id.in_(uuid_list))
            .order_by(HCPInteraction.interaction_ts.desc())
            .limit(limit)
        )
        result = session.execute(stmt)
        return [_to_dict(row) for row in result.scalars().all()]
    finally:
        session.close()
