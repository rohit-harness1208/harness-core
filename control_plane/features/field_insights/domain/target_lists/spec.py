"""Structured filter spec emitted by the LLM for Custom Target Lists.

Tenant-agnostic. The LLM maps a rep's natural-language request into a
``FilterSpec``; our code (never the LLM) runs it over persona-scoped frames.
Field names are validated against a tenant-supplied whitelist at execution
time, so this module intentionally does not enumerate allowed fields.
"""

from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class FilterCondition(BaseModel):
    """A single ``field op value`` predicate. Conditions are AND-combined."""

    field: str
    op: str
    # None for is_null/not_null; scalar for eq/ne/gt/...; [lo, hi] for
    # between; [..] for in.
    value: Any = None


class SortSpec(BaseModel):
    field: str
    dir: str = "asc"  # "asc" | "desc"


class FilterSpec(BaseModel):
    """The full spec: AND-ed filters, optional single-field sort, optional cap."""

    filters: List[FilterCondition] = Field(default_factory=list)
    sort: Optional[SortSpec] = None
    limit: Optional[int] = None
