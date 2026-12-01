"""CompositeWriterPort — the WRITE *transport* seam for post-call submission.

Given an already-shaped wire ``payload`` (the tenant shaped it — SF composite, or a
broker envelope like ExternalWriter's ``signal``) plus call metadata, POST it with the
tenant's auth and return the normalized ``{"response": …, "summary": {…}}`` the
use-case maps to a SubmitResult. Transport only — never payload shaping.

Copied from ``integrations/v2/domain/ports/crm_writer.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""

from abc import ABC, abstractmethod


class CompositeWriterPort(ABC):
    @abstractmethod
    async def submit(self, payload: dict, meta: dict) -> dict:
        """Send the pre-shaped ``payload``. ``meta`` carries call context for logging
        (session_id, …)."""
