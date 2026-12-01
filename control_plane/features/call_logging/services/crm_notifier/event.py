"""CrmEvent — one CRM outcome worth telling a human about.

Tenant-agnostic by construction: tenant, CRM and brand names arrive only as field
values. Callers decide what is safe to put in ``actor`` / ``facts`` / ``error``;
the renderer truncates ``error`` and escapes everything, but never adds data.

Copied from ``libs/crm_notifier/event.py``. Changes: imports point at this
feature's copies (and connectors' recorded copies); nothing else changed.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping


class Severity(StrEnum):
    """Drives the message header only — no routing, no sampling."""

    INFO = "info"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CrmEvent:
    kind: str  # e.g. "submit.succeeded", "submit.crm_rejected"
    severity: Severity
    tenant: str
    session_id: str | None = None
    actor: str | None = None  # the rep's user identifier, if the caller sends one
    title: str | None = None  # human header line; falls back to ``kind``
    facts: Mapping[str, str] = field(default_factory=dict)  # Block Kit fields
    error: str | None = None  # truncated by the renderer, not the caller
