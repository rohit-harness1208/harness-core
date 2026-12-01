"""Status of the v1 "Agree & Submit" feature-extraction request
(``sessions.submission_status``)."""

import time
from typing import Optional

PROCESSING = "processing"
SUBMITTED = "submitted"
UNSUBMITTED = "unsubmitted"

# A job that times out is retried by SQS (600s visibility x 3 receives on the
# end-of-call queue) and then dead-lettered with nothing left to record the
# failure, so "processing" older than every possible retry counts as failed.
STALE_PROCESSING_MS = 35 * 60 * 1000


def effective_submission_status(
    status: Optional[str],
    status_updated_at_ms: Optional[int],
    extraction_exists: bool,
    now_ms: Optional[int] = None,
) -> str:
    """The status to act on. An existing feature-extraction row always means
    submitted (it's also what locks the summary); NULL — sessions from before
    tracking — falls back to that alone."""
    if extraction_exists or status == SUBMITTED:
        return SUBMITTED
    if status == PROCESSING:
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        if now_ms - (status_updated_at_ms or 0) <= STALE_PROCESSING_MS:
            return PROCESSING
    return UNSUBMITTED
