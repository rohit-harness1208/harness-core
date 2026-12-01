"""The catalog as a fold over the event log (pure)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.events import Envelope, ToolVersionEvent
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import (
    ToolRecord,
    ToolVersion,
    VersionEntry,
    VersionStatus,
)


def apply(
    records: dict[str, ToolRecord], scope: Scope, event: ToolVersionEvent
) -> None:
    """Fold one ``tool_version`` event into ``records`` (in place on the dict;
    records themselves stay immutable)."""
    record = records.get(event.tool) or ToolRecord(scope, event.tool)
    if event.content is not None:
        version = ToolVersion.from_dict(event.content)
        if version.hash != event.hash or version.number != event.version:
            raise IntegrityError(
                f"event for {event.tool!r} v{event.version} disagrees with its content"
            )
        if event.state != VersionStatus.DRAFT:
            raise IntegrityError("a version is first recorded as a draft")
        record = record.with_version(version)
    else:
        entry = record.entry(event.version)
        if entry.version.hash != event.hash:
            raise IntegrityError(
                f"{event.tool!r} v{event.version}: event hash does not match the version"
            )
        record = record.transition(
            event.version, VersionStatus(event.state), event.reason
        )
    records[event.tool] = record


def fold(
    scope: Scope, envelopes: Iterable[Envelope]
) -> tuple[Mapping[str, ToolRecord], int]:
    """``(records by name, catalog version)``: the version counts the
    ``tool_version`` events, so only catalog changes bump it."""
    return fold_onto({}, 0, scope, envelopes)


def fold_onto(
    records: dict[str, ToolRecord],
    catalog_version: int,
    scope: Scope,
    envelopes: Iterable[Envelope],
) -> tuple[dict[str, ToolRecord], int]:
    """Fold more envelopes onto an existing fold (``records`` is changed in
    place): the incremental form of ``fold``."""
    for envelope in envelopes:
        if envelope.type != ToolVersionEvent.TYPE:
            continue
        body = envelope.body
        assert isinstance(body, ToolVersionEvent)
        apply(records, scope, body)
        catalog_version += 1
    return records, catalog_version


def record_to_json(record: ToolRecord) -> str:
    """Canonical text of a folded record (the materialized cache's row, and the
    byte-for-byte comparison of two folds)."""
    return canonical_json(
        {
            "name": record.name,
            "entries": [
                {
                    "version": entry.version.to_dict(),
                    "status": entry.status.value,
                    "reason": entry.reason,
                }
                for entry in record.entries
            ],
            "activations": list(record.activations),
        }
    )


def record_from_json(scope: Scope, text: str) -> ToolRecord:
    """Rebuild a cached record; every version's hash is re-checked, so a cache
    row whose code was edited raises ``IntegrityError``."""
    try:
        data: Any = json.loads(text)
        entries = tuple(
            VersionEntry(
                ToolVersion.from_dict(e["version"]),
                VersionStatus(e["status"]),
                e.get("reason", ""),
            )
            for e in data["entries"]
        )
        return ToolRecord(
            scope, data["name"], entries, tuple(int(n) for n in data["activations"])
        )
    except IntegrityError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise IntegrityError(f"cached record is malformed: {error}") from error


def records_digest(texts: Mapping[str, str]) -> str:
    """SHA-256 over every cached record text (name -> JSON), order independent."""
    return hashlib.sha256(canonical_json(dict(texts)).encode("utf-8")).hexdigest()


__all__ = [
    "apply",
    "fold",
    "fold_onto",
    "record_from_json",
    "record_to_json",
    "records_digest",
]
