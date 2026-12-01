"""SubmitResult — product-level outcome of a post-call submission.

Copied from ``integrations/v2/domain/models/submit.py``. Changes: imports point
at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SubmitResult:
    success: bool
    created_count: int = 0
    failed_count: int = 0
    duplicate: bool = False
    message: str = ""
    raw: dict | None = None
    # The CRM Call2 id of the saved/submitted call (parent) + its status — so the
    # FE can show the saved call and pass the id back for a later edit.
    external_call_id: str | None = None
    status: str | None = None
    # "View in CRM" deep-link for the saved/submitted call (None if unconfigured).
    record_url: str | None = None
