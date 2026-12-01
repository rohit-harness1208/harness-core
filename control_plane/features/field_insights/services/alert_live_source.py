"""Live pull of a tenant's pending alerts from its LiveAlertSource (e.g.
the first client's AIDA).

Deliberately no caching/persistence: every alerts-panel open (and every
session-history join) triggers a fresh pull, walking every page. AIDA's own
API has no rep/session filter (only group/status/pagination), so a single
tenant-wide pull is normalized once per call and then filtered in-app by the
caller (by rep, or by session_id).

Pages are fetched speculatively, in one concurrent batch, not sequentially:
AIDA doesn't require walking pages in order (page N doesn't depend on page
N-1's response), a request for a page beyond the real total is a harmless
200 with an empty `alerts` list (confirmed live — never an error), and
per-call latency is fixed overhead rather than payload-size-driven
(benchmarked live: an empty and a full page cost about the same,
~2.6-3.4s). So instead of fetching page 1 alone to learn total_pages and
only then fetching the rest (two sequential rounds, ~6.8s measured live for
a 4-page result), every page up to SPECULATIVE_PAGE_COUNT is requested in
one round — one round-trip's worth of latency regardless of how many of
those pages actually have data. Result bigger than that guess falls back to
further concurrent rounds for the remainder.

DO NOT trust AIDA's `pagination.total_pages` to decide when to stop. It is
wrong: confirmed live in QA that AIDA under-reports it (e.g. `total_pages: 4`
and even `total_pages: 1` on responses that actually have 7 / 2 pages of
data), so any code that stops at `total_pages` silently drops every alert
past that boundary — that is exactly how a rep with alerts beyond the first
~100 records saw none. We stop only on a genuinely SHORT page (fewer than
PAGE_SIZE records), which is the one signal the API reports truthfully: the
real per-page row count. See ``_page_is_full`` for why a short *merged* page
means every underlying group is exhausted.

Copied from ``libs/alerts/alert_live_source.py``. Changes: the provider type
is the field-insights extension point ``LiveAlertSource`` (the copy of
``libs.tenant_contract.alerts.AlertSourceProvider``; client packs step 1).
"""

import asyncio
import time
from typing import List

from libs.logging.logging import get_logger

from control_plane.features.field_insights.domain.alert_poll_models import (
    NormalizedAlert,
    PollPageResult,
)
from control_plane.features.field_insights.extension_points import LiveAlertSource

logger = get_logger(__name__)

# Page size for the alert-source pull. Latency here is per-call overhead, not
# payload-size-driven (an empty and a full page cost about the same), so a
# larger page just means fewer round-trips to reach the end — pagination stops
# on the first page that returns fewer than PAGE_SIZE rows.
PAGE_SIZE = 50
# First-round guess: covers every real pull observed so far (61 records / 4
# pages) with margin. Wrong guesses are harmless (an unneeded page just
# comes back empty) — the cost of guessing high is a few wasted AIDA calls
# in the same round-trip, not extra latency.
SPECULATIVE_PAGE_COUNT = 5
# Guard against unbounded pagination (and unbounded concurrent requests) on
# a misbehaving/huge source response.
MAX_PAGES = 25


async def _fetch_pages(provider: LiveAlertSource, pages) -> List[PollPageResult]:
    """Fetch every page in ``pages`` concurrently. A single page failing (a
    flaky call, a transient 5xx, an outright alert-source outage on that one
    request) must not sink the whole batch — both callers of
    ``get_pending_alerts_live`` today treat ANY exception from here as total
    failure (the alerts panel 500s; the session-history join silently drops
    every alert), even when only one of five concurrent pages actually
    failed. Failed pages are logged and dropped; a partial result beats none.
    ``pages`` is a ``range`` (safe to iterate twice — unlike a generator)."""
    results = await asyncio.gather(
        *(provider.poll_page(since=None, page=page, limit=PAGE_SIZE) for page in pages),
        return_exceptions=True,
    )
    ok: List[PollPageResult] = []
    for page, result in zip(pages, results):
        if isinstance(result, BaseException):
            logger.warning(
                "alerts live-pull: page %d failed, skipping it: %s", page, result
            )
            continue
        ok.append(result)
    return ok


def _page_is_full(result: PollPageResult) -> bool:
    """Whether a page came back FULL — i.e. there may be more after it.

    ``poll_page`` fires every group (solid + heme) for the same page number
    and MERGES their records, so ``raw_records`` holds up to
    ``len(groups) * PAGE_SIZE`` rows. A group has more pages only if its own
    page was full (== PAGE_SIZE), which makes the merged count >= PAGE_SIZE.
    Contrapositive: a merged page with FEWER than PAGE_SIZE rows means no
    single group filled a page, so every group is exhausted — safe to stop.
    Hence ``>= PAGE_SIZE`` is a sound "keep going" signal (it can over-fetch
    one harmless empty round when a group ends exactly on a page boundary,
    never under-fetch)."""
    return len(result.raw_records) >= PAGE_SIZE


async def get_pending_alerts_live(
    provider: LiveAlertSource,
) -> List[NormalizedAlert]:
    """Every pending alert for this tenant, normalized, via a fresh live
    pull — one speculative concurrent batch, then further concurrent rounds
    while the last page keeps coming back full. Best-effort: an alert-source
    outage that fails every page in the first batch returns an empty list
    rather than raising, same as a partial failure returns whatever pages
    did come back.

    Paging stops on a SHORT page, never on AIDA's ``total_pages`` (which is
    wrong — see the module docstring)."""
    t0 = time.monotonic()
    first_batch = await _fetch_pages(provider, range(1, SPECULATIVE_PAGE_COUNT + 1))
    t1 = time.monotonic()
    if not first_batch:
        logger.warning(
            "alerts live-pull: every page in the first batch failed; "
            "returning no alerts rather than erroring"
        )
        return []
    raw_pages = [result.raw_records for result in first_batch]

    # Keep fetching further concurrent rounds as long as the highest page we
    # have so far came back full — a short page is the only trustworthy
    # end-of-data signal (total_pages lies). Bounded by MAX_PAGES.
    def _highest_page_full(batch: List[PollPageResult]) -> bool:
        # A dropped (failed) highest page is treated as "maybe more" so a
        # transient failure near the boundary can't truncate the result; the
        # MAX_PAGES cap stops any runaway.
        if not batch:
            return True
        top = max(batch, key=lambda r: r.current_page)
        if top.current_page < max_fetched:
            return True  # the highest expected page failed — uncertain, keep going
        return _page_is_full(top)

    max_fetched = SPECULATIVE_PAGE_COUNT
    more = _highest_page_full(first_batch)
    t2 = t1
    while more and max_fetched < MAX_PAGES:
        start = max_fetched + 1
        end = min(max_fetched + SPECULATIVE_PAGE_COUNT, MAX_PAGES)
        rest = await _fetch_pages(provider, range(start, end + 1))
        t2 = time.monotonic()
        if not rest:
            # Whole round failed — stop rather than spin to MAX_PAGES.
            logger.warning(
                "alerts live-pull: pages %d-%d all failed; stopping pagination",
                start,
                end,
            )
            break
        raw_pages.extend(result.raw_records for result in rest)
        max_fetched = end
        more = _highest_page_full(rest)

    normalized: List[NormalizedAlert] = []
    for raw_records in raw_pages:
        for raw in raw_records:
            try:
                normalized.append(provider.normalize(raw))
            except Exception as e:
                logger.warning("Skipping unnormalizable live alert record: %s", e)
    t3 = time.monotonic()

    logger.debug(
        "alerts live-pull timing: first_batch=%.3fs extra_rounds=%.3fs "
        "normalize=%.3fs total=%.3fs pages_fetched=%d records=%d",
        t1 - t0,
        t2 - t1,
        t3 - t2,
        t3 - t0,
        max_fetched,
        len(normalized),
    )
    return normalized
