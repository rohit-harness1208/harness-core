"""Duplicate-check helper — pure extraction of external ids from a composite.

SRP: given the composite about to be submitted + the tenant's (sObject, field)
dedup specs, collect the external-id values already present in the payload. The
async "do any exist?" query lives in the SubmitPostCall use-case.

Copied from ``integrations/v2/domain/services/dedup.py``. Changes: imports
point at this feature's copies (and connectors' recorded copies); nothing else
changed.
"""


def collect_external_ids(
    composite: dict, specs: tuple[tuple[str, str], ...]
) -> dict[tuple[str, str], list[str]]:
    """Map each (sObject, field) spec → the external-id values in the composite."""
    sub_requests = composite.get("compositeRequest", []) or []
    found: dict[tuple[str, str], list[str]] = {}
    for sobject, field in specs:
        ids: list[str] = []
        for sub in sub_requests:
            url = (sub.get("url") or "").rstrip("/")
            if url.endswith(sobject):
                value = (sub.get("body") or {}).get(field)
                if value:
                    ids.append(value)
        if ids:
            found[(sobject, field)] = ids
    return found
