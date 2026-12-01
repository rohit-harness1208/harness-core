from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any

from rapidfuzz import fuzz, process
from sqlalchemy import func, select

from libs.database.hcp_structured_models import PayerAccess
from libs.database.sync_session import SyncSessionLocal
from libs.database.tenant_repository import get_tenant_id_by_name

FUZZY_PAYER_MATCH_LIMIT = 3
FUZZY_PAYER_MATCH_THRESHOLD = 75


def _escape_like_term(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


def _clean_string(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_upper(value: str | None) -> str | None:
    text = _clean_string(value)
    return text.upper() if text else None


def _normalize_match_text(value: str) -> str:
    return "".join(character for character in value.upper() if character.isalnum())


def _payer_acronym(value: str) -> str:
    text = value.replace("-", " ").replace("/", " ")
    spaced = []
    previous = ""
    for character in text:
        if previous and previous.islower() and character.isupper():
            spaced.append(" ")
        spaced.append(character)
        previous = character
    words = [
        "".join(ch for ch in word if ch.isalnum()) for word in "".join(spaced).split()
    ]
    letters = []
    for word in words:
        upper_word = word.upper()
        if upper_word:
            letters.append(upper_word[0])
    return "".join(letters)


def _exact_payer_name_matches(
    query: str,
    candidates: list[str],
    *,
    limit: int = FUZZY_PAYER_MATCH_LIMIT,
) -> list[str]:
    query_lower = query.lower().strip()
    normalized_query = _normalize_match_text(query)
    matches = []
    seen = set()
    for candidate in candidates:
        candidate_lower = candidate.lower()
        normalized_candidate = _normalize_match_text(candidate)
        acronym = _payer_acronym(candidate)
        is_match = (
            query_lower in candidate_lower
            or normalized_query in normalized_candidate
            or normalized_candidate in normalized_query
            or (normalized_query and normalized_query == acronym)
        )
        if is_match and candidate not in seen:
            matches.append(candidate)
            seen.add(candidate)
        if len(matches) >= limit:
            break
    return matches


def _best_fuzzy_payer_names(
    query: str,
    candidates: list[str],
    *,
    limit: int = FUZZY_PAYER_MATCH_LIMIT,
    threshold: int = FUZZY_PAYER_MATCH_THRESHOLD,
) -> list[str]:
    exact_matches = _exact_payer_name_matches(query, candidates, limit=limit)
    if exact_matches:
        return exact_matches

    candidate_payload = [
        {
            "name": candidate,
            "normalized_name": _normalize_match_text(candidate),
            "acronym": _payer_acronym(candidate),
        }
        for candidate in candidates
        if candidate
    ]
    if not candidate_payload:
        return []

    normalized_query = _normalize_match_text(query)
    normalized_names = [candidate["normalized_name"] for candidate in candidate_payload]
    name_results = process.extract(
        normalized_query,
        normalized_names,
        scorer=fuzz.ratio,
        limit=limit,
    )
    acronym_results = process.extract(
        normalized_query,
        [candidate["acronym"] for candidate in candidate_payload],
        scorer=fuzz.ratio,
        limit=limit,
    )

    scored_by_index = {}
    for _, score, candidate_index in [*name_results, *acronym_results]:
        scored_by_index[candidate_index] = max(
            scored_by_index.get(candidate_index, 0),
            score,
        )

    ranked = sorted(
        scored_by_index.items(),
        key=lambda item: (-item[1], candidate_payload[item[0]]["name"]),
    )
    return [
        candidate_payload[candidate_index]["name"]
        for candidate_index, score in ranked[:limit]
        if score >= threshold
    ]


def _to_dict(row: PayerAccess) -> dict[str, Any]:
    result = {}
    for column in row.__table__.columns:
        value = getattr(row, column.name)
        if isinstance(value, uuid.UUID):
            value = str(value)
        elif isinstance(value, Decimal):
            value = float(value)
        result[column.name] = value
    return result


def _build_filters(
    tenant_uuid: uuid.UUID,
    *,
    payer_name: str | None = None,
    mco_id: str | None = None,
    brand: str | None = None,
    competitor_product: str | None = None,
    book_of_business: str | None = None,
    states: list[str] | None = None,
    data_month: str | None = None,
    include_national: bool = False,
    payer_names: list[str] | None = None,
) -> list:
    filters = [PayerAccess.tenant_id == tenant_uuid]

    normalized_mco_id = _clean_string(mco_id)
    if normalized_mco_id:
        filters.append(PayerAccess.mco_id == normalized_mco_id)

    normalized_payer_name = _clean_string(payer_name)
    if normalized_payer_name:
        payer_pattern = f"%{_escape_like_term(normalized_payer_name)}%"
        filters.append(PayerAccess.mco_name.ilike(payer_pattern, escape="\\"))
    elif payer_names:
        filters.append(PayerAccess.mco_name.in_(payer_names))

    normalized_brand = _normalize_upper(brand)
    if normalized_brand:
        filters.append(PayerAccess.gne_product == normalized_brand)

    normalized_competitor = _normalize_upper(competitor_product)
    if normalized_competitor:
        filters.append(PayerAccess.comp_product == normalized_competitor)

    normalized_book = _normalize_upper(book_of_business)
    if normalized_book:
        filters.append(PayerAccess.book_of_business == normalized_book)

    normalized_states = [
        state
        for state in (_normalize_upper(value) for value in (states or []))
        if state
    ]
    if normalized_states:
        filters.append(PayerAccess.state.in_(normalized_states))
    elif not include_national:
        filters.append(PayerAccess.geography_type == "STATE")
        filters.append(PayerAccess.state != "NATIONAL")

    normalized_month = _clean_string(data_month)
    if normalized_month:
        filters.append(PayerAccess.data_month == normalized_month)

    return filters


def _execute_payer_access_query(
    session, filters: list, *, limit: int
) -> list[dict[str, Any]]:
    stmt = (
        select(PayerAccess)
        .where(*filters)
        .order_by(
            PayerAccess.data_month.desc(),
            PayerAccess.mco_name.asc(),
            PayerAccess.state.asc(),
            PayerAccess.book_of_business.asc(),
            PayerAccess.comp_product.asc(),
        )
        .limit(limit)
    )
    result = session.execute(stmt)
    return [_to_dict(row) for row in result.scalars().all()]


def _apply_latest_month_filter(
    session,
    filters: list,
    *,
    latest_only: bool,
    data_month: str | None,
) -> list | None:
    if not latest_only or _clean_string(data_month):
        return filters

    latest_month = session.execute(
        select(func.max(PayerAccess.data_month)).where(*filters)
    ).scalar_one_or_none()
    if not latest_month:
        return None
    return [*filters, PayerAccess.data_month == latest_month]


def _get_distinct_payer_names(session, filters: list) -> list[str]:
    result = session.execute(
        select(PayerAccess.mco_name)
        .where(*filters)
        .distinct()
        .order_by(PayerAccess.mco_name.asc())
    )
    return [name for name in result.scalars().all() if name]


def get_payer_access_snapshot(
    *,
    tenant_id: str,
    payer_limit: int = 12,
) -> dict[str, Any]:
    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return {
            "months": [],
            "brands": [],
            "books_of_business": [],
            "geography_types": [],
            "sample_payers": [],
        }

    session = SyncSessionLocal()
    try:
        base_filter = PayerAccess.tenant_id == tenant_uuid
        months = (
            session.execute(
                select(PayerAccess.data_month)
                .where(base_filter)
                .distinct()
                .order_by(PayerAccess.data_month.desc())
            )
            .scalars()
            .all()
        )
        brands = (
            session.execute(
                select(PayerAccess.gne_product)
                .where(base_filter)
                .distinct()
                .order_by(PayerAccess.gne_product.asc())
            )
            .scalars()
            .all()
        )
        books = (
            session.execute(
                select(PayerAccess.book_of_business)
                .where(base_filter)
                .distinct()
                .order_by(PayerAccess.book_of_business.asc())
            )
            .scalars()
            .all()
        )
        geography_types = (
            session.execute(
                select(PayerAccess.geography_type)
                .where(base_filter)
                .distinct()
                .order_by(PayerAccess.geography_type.asc())
            )
            .scalars()
            .all()
        )
        payer_rows = session.execute(
            select(PayerAccess.mco_name, PayerAccess.mco_id)
            .where(base_filter)
            .group_by(PayerAccess.mco_name, PayerAccess.mco_id)
            .order_by(PayerAccess.mco_name.asc())
            .limit(max(1, min(int(payer_limit or 12), 50)))
        ).all()
        return {
            "months": [month for month in months if month],
            "brands": [brand for brand in brands if brand],
            "books_of_business": [book for book in books if book],
            "geography_types": [geo for geo in geography_types if geo],
            "sample_payers": [
                {"mco_name": mco_name, "mco_id": mco_id}
                for mco_name, mco_id in payer_rows
                if mco_name and mco_id
            ],
        }
    finally:
        session.close()


def get_payer_access(
    *,
    tenant_id: str,
    payer_name: str | None = None,
    mco_id: str | None = None,
    brand: str | None = None,
    competitor_product: str | None = None,
    book_of_business: str | None = None,
    states: list[str] | None = None,
    data_month: str | None = None,
    latest_only: bool = True,
    include_national: bool = False,
    limit: int = 50,
) -> list[dict[str, Any]]:
    if not _clean_string(payer_name) and not _clean_string(mco_id):
        raise ValueError("Either payer_name or mco_id is required")

    tenant_uuid = get_tenant_id_by_name(tenant_id)
    if not tenant_uuid:
        return []

    session = SyncSessionLocal()
    try:
        safe_limit = max(1, min(int(limit or 50), 200))
        filters = _build_filters(
            tenant_uuid,
            payer_name=payer_name,
            mco_id=mco_id,
            brand=brand,
            competitor_product=competitor_product,
            book_of_business=book_of_business,
            states=states,
            data_month=data_month,
            include_national=include_national,
        )
        exact_filters = _apply_latest_month_filter(
            session,
            filters,
            latest_only=latest_only,
            data_month=data_month,
        )
        if exact_filters is not None:
            rows = _execute_payer_access_query(
                session,
                exact_filters,
                limit=safe_limit,
            )
            if rows:
                return rows

        if _clean_string(mco_id) or not _clean_string(payer_name):
            return []

        scoped_filters = _build_filters(
            tenant_uuid,
            brand=brand,
            competitor_product=competitor_product,
            book_of_business=book_of_business,
            states=states,
            data_month=data_month,
            include_national=include_national,
        )
        candidate_names = _get_distinct_payer_names(session, scoped_filters)
        fuzzy_names = _best_fuzzy_payer_names(payer_name, candidate_names)
        if not fuzzy_names:
            return []

        fuzzy_filters = _build_filters(
            tenant_uuid,
            payer_names=fuzzy_names,
            brand=brand,
            competitor_product=competitor_product,
            book_of_business=book_of_business,
            states=states,
            data_month=data_month,
            include_national=include_national,
        )
        fuzzy_filters = _apply_latest_month_filter(
            session,
            fuzzy_filters,
            latest_only=latest_only,
            data_month=data_month,
        )
        if fuzzy_filters is None:
            return []
        return _execute_payer_access_query(session, fuzzy_filters, limit=safe_limit)
    finally:
        session.close()
