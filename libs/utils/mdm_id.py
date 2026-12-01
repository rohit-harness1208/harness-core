import pandas as pd


def normalize_mdm_id(value: object) -> str | None:
    """Normalize MDM IDs for reliable string comparison across CSV/DB paths."""
    if pd.isna(value):
        return None

    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"none", "null", "nan"}:
        return None

    if normalized.endswith(".0") and normalized[:-2].isdigit():
        return normalized[:-2]

    return normalized
