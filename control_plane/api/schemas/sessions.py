"""Request bodies for ``/session`` (copied from ``session/routes/session.py``).

The response models stay in ``libs.data_models.session`` (shared data shapes).
"""

from typing import List, Optional

from pydantic import BaseModel


class UpdateConversationSummaryRequest(BaseModel):
    conversation_summary: str
    # Optional edited HCP / account names. When provided they are written back
    # onto the session's stored ``hcps`` items (matched positionally against the
    # names surfaced on GET). Omit to leave the stored names untouched.
    hcp: Optional[List[str]] = None
    account: Optional[List[str]] = None


__all__ = ["UpdateConversationSummaryRequest"]
