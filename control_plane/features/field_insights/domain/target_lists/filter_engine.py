"""Compile a :class:`FilterSpec` into a pandas operation over a frame.

Tenant-agnostic and deterministic: the same spec always produces the same
rows for the same frame. The caller is responsible for supplying a frame
whose columns are named after the spec's *fields* (the caller materializes
derived fields as columns) and for passing ``allowed_fields`` — the set of
fields the current caller/persona may reference. Any field outside that set
is rejected here, which is how persona gating is enforced server-side.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

from control_plane.features.field_insights.domain.target_lists.spec import (
    FilterCondition,
    FilterSpec,
)

# Operator groups.
_COMPARISON_OPS = {"eq", "ne", "gt", "gte", "lt", "lte"}
_RANGE_OPS = {"between"}
_MEMBERSHIP_OPS = {"in"}
_STRING_OPS = {"contains"}
_NULL_OPS = {"is_null", "not_null"}

VALID_OPERATORS = (
    _COMPARISON_OPS | _RANGE_OPS | _MEMBERSHIP_OPS | _STRING_OPS | _NULL_OPS
)

# Operators whose operand is numeric and therefore benefit from coercing the
# target column to numeric first (guards object columns holding numbers-as-text
# and avoids ``None > 5`` TypeErrors).
_NUMERIC_COERCE_OPS = _COMPARISON_OPS | _RANGE_OPS


class FilterSpecError(ValueError):
    """Raised for a malformed spec or a field the caller may not use."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _condition_mask(series: "pd.Series", condition: FilterCondition) -> "pd.Series":
    op = condition.op
    value = condition.value

    if op in _NULL_OPS:
        return series.isna() if op == "is_null" else series.notna()

    if op in _STRING_OPS:
        if value is None:
            raise FilterSpecError(
                f"op 'contains' requires a value (field '{condition.field}')"
            )
        return series.astype("string").str.contains(str(value), case=False, na=False)

    if op in _MEMBERSHIP_OPS:
        if not isinstance(value, (list, tuple, set)):
            raise FilterSpecError(
                f"op 'in' requires a list value (field '{condition.field}')"
            )
        values = list(value)
        # Case-insensitive membership for string values. HCP data is stored
        # upper-cased (e.g. 'ATLANTA', 'NEPHROLOGY') while the LLM/user supplies
        # natural case ('Atlanta', 'nephrology'); an exact match would return
        # zero. Non-string value lists keep exact matching.
        if values and all(isinstance(v, str) for v in values):
            wanted = {v.strip().casefold() for v in values}
            folded = series.astype("string").str.strip().str.casefold()
            return folded.isin(wanted).fillna(False)
        return series.isin(values)

    if op in _RANGE_OPS:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise FilterSpecError(
                f"op 'between' requires a [low, high] value (field '{condition.field}')"
            )
        low, high = value
        target = pd.to_numeric(series, errors="coerce") if _is_number(low) else series
        return target.between(low, high)

    if op in _COMPARISON_OPS:
        # String eq/ne is case-insensitive (HCP fields like city/state/specialty
        # are stored upper-cased; see the membership note). Numeric and ordered
        # comparisons (gt/gte/lt/lte) are unchanged.
        if op in ("eq", "ne") and isinstance(value, str):
            folded = series.astype("string").str.strip().str.casefold()
            equal = (folded == value.strip().casefold()).fillna(False)
            return equal if op == "eq" else ~equal
        target = pd.to_numeric(series, errors="coerce") if _is_number(value) else series
        if op == "eq":
            return target == value
        if op == "ne":
            return target != value
        if op == "gt":
            return target > value
        if op == "gte":
            return target >= value
        if op == "lt":
            return target < value
        if op == "lte":
            return target <= value

    raise FilterSpecError(
        f"unknown operator '{op}' (field '{condition.field}'); valid: {sorted(VALID_OPERATORS)}"
    )


def _validate_field(field: str, allowed_fields: set, columns: Iterable[str]) -> None:
    if field not in allowed_fields:
        raise FilterSpecError(f"field '{field}' is not available for this user")
    if field not in set(columns):
        # Allowed by policy but not materialized — a programming error in the
        # caller, surfaced rather than silently dropping the predicate.
        raise FilterSpecError(f"field '{field}' is not present in the data frame")


def apply_filter_spec(
    df: "pd.DataFrame",
    spec: FilterSpec,
    allowed_fields: Iterable[str],
    *,
    max_limit: Optional[int] = None,
) -> "pd.DataFrame":
    """Return the subset of ``df`` matching ``spec``.

    ``df`` columns must be named after spec fields (caller materializes derived
    fields as columns). ``allowed_fields`` gates which fields may be referenced.
    Sorting a numeric column descending places ``+inf`` (used by callers to
    encode "never" / open-ended) first, i.e. NULLS-FIRST semantics.
    """
    allowed = set(allowed_fields)

    mask = pd.Series(True, index=df.index)
    for condition in spec.filters:
        _validate_field(condition.field, allowed, df.columns)
        if condition.op not in VALID_OPERATORS:
            raise FilterSpecError(
                f"unknown operator '{condition.op}'; valid: {sorted(VALID_OPERATORS)}"
            )
        cond_mask = _condition_mask(df[condition.field], condition)
        mask &= cond_mask.reindex(df.index).fillna(False)

    result = df[mask]

    if spec.sort is not None:
        _validate_field(spec.sort.field, allowed, df.columns)
        ascending = str(spec.sort.dir).lower() != "desc"
        result = result.sort_values(
            by=spec.sort.field, ascending=ascending, na_position="last"
        )

    limit = spec.limit
    if max_limit is not None:
        limit = max_limit if limit is None else min(int(limit), int(max_limit))
    if limit is not None:
        if int(limit) < 0:
            raise FilterSpecError("limit must be >= 0")
        result = result.head(int(limit))

    return result
