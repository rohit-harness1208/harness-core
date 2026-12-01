import re


def redact_sensitive_content(text: str) -> str:
    """Replace <redact>content</redact> tags with [REDACTED] in text."""
    if not isinstance(text, str):
        return text

    # Replace <redact>...</redact> with [REDACTED]
    return re.sub(r"<redact>.*?</redact>", "[REDACTED]", text, flags=re.DOTALL)
