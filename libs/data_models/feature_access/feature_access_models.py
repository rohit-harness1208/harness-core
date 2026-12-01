"""Pydantic request models for the feature access admin API
(``/api/admin/feature_access``, routes in ``feature_access.routes.admin``).

Every body forbids unknown fields, so a typo — or an attempt to change an
immutable field such as ``feature_key`` on PATCH — is a 422, not a silent
no-op. PATCH bodies carry the ``updated_at`` the caller loaded (optimistic
concurrency: a mismatch is ``409 stale_update``).
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict


class FeatureCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_key: str
    name: str
    description: Optional[str] = None
    is_enabled: bool = False
    group_ids: list[str] = []
    rule: Optional[dict[str, Any]] = None


class FeaturePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    description: Optional[str] = None
    is_enabled: Optional[bool] = None
    group_ids: Optional[list[str]] = None
    rule: Optional[dict[str, Any]] = None
    updated_at: datetime


class GroupCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    identified_by: str
    identifier_value: list[str] = []


class GroupPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    add: list[str] = []
    remove: list[str] = []
    updated_at: datetime


class EvaluateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Optional[str] = None
    user_id: Optional[str] = None
