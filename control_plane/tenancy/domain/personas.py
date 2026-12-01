"""Personas a tenant defines, and the persona a user is assigned to."""

from __future__ import annotations

import uuid
from datetime import date

from pydantic import BaseModel, ConfigDict


class Persona(BaseModel):
    """One row of ``personas``: a persona code and its display name."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    id: uuid.UUID
    tenant_id: uuid.UUID
    persona_code: str
    name: str


class PersonaAssignment(BaseModel):
    """One row of ``persona_mapping`` with its persona's code."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    tenant_id: uuid.UUID
    user_id: uuid.UUID
    persona_id: uuid.UUID
    persona_code: str
    product: str | None = None
    ta: str | None = None
    sub_ta: str | None = None
    sub_tas: tuple[str, ...] = ()
    ecosystem_code: tuple[str, ...] = ()
    ecosystem_name: tuple[str, ...] = ()
    assignment_start_date: tuple[date, ...] = ()
    assignment_end_date: tuple[date, ...] = ()
