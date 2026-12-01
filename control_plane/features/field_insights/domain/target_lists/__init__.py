"""Tenant-agnostic building blocks for Custom Target Lists.

`spec` defines the structured filter spec the LLM emits; `filter_engine`
compiles that spec against a pandas frame. Neither knows anything about a
specific tenant — tenants supply their own persona-scoped frames and the
field -> column mapping (see each tenant's ``tenant_config.json``).

Copied from ``libs/target_lists/`` (``spec``, ``filter_engine``,
``owner_key``). Unchanged apart from imports; the client agent tools keep
using ``libs.target_lists`` until the client packs move (phase 10).
"""

from control_plane.features.field_insights.domain.target_lists.filter_engine import (
    VALID_OPERATORS,
    FilterSpecError,
    apply_filter_spec,
)
from control_plane.features.field_insights.domain.target_lists.owner_key import (
    OWNER_KEY_SEP,
    compose_owner_key,
)
from control_plane.features.field_insights.domain.target_lists.spec import (
    FilterCondition,
    FilterSpec,
    SortSpec,
)

__all__ = [
    "FilterCondition",
    "FilterSpec",
    "SortSpec",
    "FilterSpecError",
    "VALID_OPERATORS",
    "apply_filter_spec",
    "OWNER_KEY_SEP",
    "compose_owner_key",
]
