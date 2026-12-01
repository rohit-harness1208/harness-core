"""
Data-derived schema digest for the Polaris CSV-backed DataFrames.

Replaces the hand-maintained physical schema (column lists / dtypes) that used to
live in `field_force_data_context.py` and the `field-force-data-model` skill. The
digest is computed from the same on-disk CSVs the executor loads (synced from S3
into `POLARIS_LOCAL_PATH`). Semantic content (joins, vocabulary, gotchas) stays
in the skill.

v1 scope: CSV-backed frames only. Warehouse / Postgres / `query_db` discovery is
out of scope (see ENG-461).
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from libs.logging.logging import get_logger
from libs.utils.s3_sync import POLARIS_LOCAL_PATH

logger = get_logger(__name__)

# Cap on column-stat work for very wide frames; keeps digest cheap and bounded.
_MAX_TOP_VALUES = 5
_TOP_VALUE_LABEL_TRUNC = 60


@dataclass(frozen=True)
class FrameManifest:
    """Per-CSV manifest entry used for invalidation."""

    stem: str
    path: str
    size: int
    mtime_ns: int
    etag: Optional[str] = None


@dataclass
class SchemaDigest:
    """Materialized digest of the on-disk Polaris CSVs."""

    text: str
    manifest: dict
    manifest_hash: str
    stems: list = field(default_factory=list)


def _read_etag(csv_path: Path) -> Optional[str]:
    """Return the sidecar ETag written by `s3_sync.fetch_if_changed`, if present."""
    etag_path = csv_path.with_suffix(csv_path.suffix + ".etag")
    try:
        return etag_path.read_text().strip() or None
    except FileNotFoundError:
        return None
    except OSError:
        return None


def _polaris_csv_stems() -> list[str]:
    """Lazy import to dodge a circular dependency through tools/__init__.py."""
    from libs.tenant_configs.gene.workflow_tools.tools.python_executor import (
        _POLARIS_CSV_STEMS,
    )

    return list(_POLARIS_CSV_STEMS)


def compute_manifest(data_dir: Path | str | None = None) -> dict:
    """
    Build a manifest of {stem: FrameManifest-as-dict} for all available Polaris CSVs.

    Uses ETag (from S3 sync) when available, plus filesystem mtime + size as a
    fallback. Missing files are skipped — the executor is already tolerant of
    them.
    """
    base = Path(data_dir) if data_dir else POLARIS_LOCAL_PATH
    manifest: dict[str, dict] = {}
    for stem in _polaris_csv_stems():
        csv_path = base / f"{stem}.csv"
        if not csv_path.exists():
            continue
        try:
            stat = csv_path.stat()
        except OSError as e:
            logger.warning("[polaris-schema] stat failed for %s: %s", csv_path, e)
            continue
        manifest[stem] = {
            "stem": stem,
            "path": str(csv_path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "etag": _read_etag(csv_path),
        }
    return manifest


def manifest_hash(manifest: dict) -> str:
    """Stable sha256 hash of the manifest. Empty manifest hashes to a sentinel."""
    if not manifest:
        return "empty"
    payload = json.dumps(manifest, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_int(n: int) -> str:
    return f"{n:,}"


def _summarise_column(series) -> dict:
    """Compact stats for a single pandas Series. No row samples (per v1 scope)."""
    import pandas as pd  # local import to keep module import-cheap

    info: dict = {
        "dtype": str(series.dtype),
        "non_null": int(series.notna().sum()),
        "null": int(series.isna().sum()),
        "n_unique": int(series.nunique(dropna=True)),
    }

    is_numeric = pd.api.types.is_numeric_dtype(
        series
    ) and not pd.api.types.is_bool_dtype(series)
    if is_numeric:
        non_null = series.dropna()
        if len(non_null):
            try:
                info["min"] = float(non_null.min())
                info["max"] = float(non_null.max())
                info["mean"] = round(float(non_null.mean()), 4)
            except (TypeError, ValueError):
                pass
    elif pd.api.types.is_bool_dtype(series):
        info["true_count"] = int(series.fillna(False).sum())
    else:
        # Object / string / categorical: top values give the LLM a quick sense
        # of categorical shape without becoming row-level samples.
        try:
            top = series.dropna().value_counts().head(_MAX_TOP_VALUES)
            if len(top):
                info["top_values"] = [
                    {
                        "value": str(v)[:_TOP_VALUE_LABEL_TRUNC],
                        "count": int(c),
                    }
                    for v, c in top.items()
                ]
        except (TypeError, ValueError):
            pass

    return info


def _format_column_line(name: str, info: dict) -> str:
    """One human-readable line per column."""
    parts = [
        f"  - {name} ({info['dtype']})",
        f"non_null={_format_int(info['non_null'])}",
        f"unique={_format_int(info['n_unique'])}",
    ]
    if info.get("null"):
        parts.append(f"null={_format_int(info['null'])}")
    if "min" in info and "max" in info:
        parts.append(f"min={info['min']}")
        parts.append(f"max={info['max']}")
        if "mean" in info:
            parts.append(f"mean={info['mean']}")
    if "true_count" in info:
        parts.append(f"true={_format_int(info['true_count'])}")
    if "top_values" in info:
        rendered = ", ".join(
            f"{tv['value']}×{_format_int(tv['count'])}" for tv in info["top_values"]
        )
        parts.append(f"top=[{rendered}]")
    return " | ".join(parts)


def _build_frame_section(stem: str, df) -> str:
    rows, cols = df.shape
    header = f"## {stem}  ({_format_int(rows)} rows × {cols} cols)"
    lines = [header]
    for col in df.columns:
        info = _summarise_column(df[col])
        lines.append(_format_column_line(col, info))
    return "\n".join(lines)


def build_polaris_schema_digest(
    data_dir: Path | str | None = None,
) -> SchemaDigest:
    """
    Read each available Polaris CSV from disk and produce a verbose,
    data-derived schema digest plus a manifest hash for invalidation.

    Cheap-to-rebuild but not free — call only on first need or when the
    manifest changes (graph node handles gating).
    """
    import pandas as pd  # local import keeps cold-start cheap

    base = Path(data_dir) if data_dir else POLARIS_LOCAL_PATH
    manifest = compute_manifest(base)
    if not manifest:
        empty_text = (
            "# Polaris Data Schema\n\n"
            "(no Polaris CSVs are available locally — sync may have failed)"
        )
        return SchemaDigest(
            text=empty_text, manifest={}, manifest_hash="empty", stems=[]
        )

    sections: list[str] = []
    loaded_stems: list[str] = []
    for stem, entry in manifest.items():
        csv_path = Path(entry["path"])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = pd.read_csv(csv_path)
        except Exception as e:
            logger.warning("[polaris-schema] read_csv failed for %s: %s", csv_path, e)
            sections.append(f"## {stem}\n  (failed to read: {e})")
            continue
        sections.append(_build_frame_section(stem, df))
        loaded_stems.append(stem)

    digest_hash = manifest_hash(manifest)
    intro = (
        "# Polaris Data Schema (data-derived)\n\n"
        f"DataFrames available in `python_executor`: {', '.join(loaded_stems)}.\n"
        "Counts, dtypes, and column stats below are read directly from the synced "
        "CSVs — they reflect the current shape of the data, not a hand-maintained "
        "list. Treat the join keys, vocabulary, and gotchas in the "
        "`field-force-data-model` skill as the semantic companion to this digest.\n"
    )
    text = intro + "\n" + "\n\n".join(sections)
    return SchemaDigest(
        text=text,
        manifest=manifest,
        manifest_hash=digest_hash,
        stems=loaded_stems,
    )
