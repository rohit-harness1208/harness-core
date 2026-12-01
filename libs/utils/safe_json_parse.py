import json


def safe_parse_json(value: str):
    """Safely parse a string as JSON, or return it as-is if not valid JSON."""
    if not isinstance(value, str):
        return value  # already parsed or not a string

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        # not a valid JSON string, return original.
        return value
