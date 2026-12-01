"""Pure renderer: CrmEvent -> Slack Block Kit message.

Layout mirrors the existing post-call CRM Slack message (header, a ``section`` of
``*Label:*`` fields, an optional error block, an ``Environment | Tenant`` context
footer) so both CRM integrations read the same in the channel.

Copied from ``libs/crm_notifier/render.py``. Changes: imports point at this
feature's copies (and connectors' recorded copies); nothing else changed.
"""

from control_plane.features.call_logging.services.crm_notifier.event import (
    CrmEvent,
    Severity,
)

ERROR_MAX_CHARS = 500
_HEADER_MAX_CHARS = 150  # Slack plain_text header limit
_FIELD_MAX_CHARS = 200
_MAX_FIELDS = 10  # Slack section.fields limit

_SEVERITY_EMOJI = {
    Severity.INFO: ":white_check_mark:",
    Severity.WARN: ":warning:",
    Severity.ERROR: ":x:",
}


def _escape(text: str) -> str:
    """Slack mrkdwn control characters — stops CRM/exception text from forming
    links or mentions (e.g. ``<!channel>``)."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def truncate_error(error: str) -> str:
    return error[:ERROR_MAX_CHARS] if len(error) > ERROR_MAX_CHARS else error


def _field(label: str, value: object) -> dict:
    shown = _clip(str(value), _FIELD_MAX_CHARS) if value not in (None, "") else "N/A"
    return {"type": "mrkdwn", "text": f"*{_escape(label)}:*\n`{_escape(shown)}`"}


def header_text(event: CrmEvent) -> str:
    emoji = _SEVERITY_EMOJI.get(event.severity, "")
    return _clip(f"{emoji} {event.title or event.kind}".strip(), _HEADER_MAX_CHARS)


def render(
    event: CrmEvent,
    environment: str | None = None,
    dashboard_url: str | None = None,
) -> dict:
    """Build the webhook JSON body for ``event``. Pure — no I/O, no env reads.
    ``dashboard_url`` (optional) adds a button to the admin dashboard where the
    call's logged payloads can be inspected."""
    title = event.title or event.kind
    fields = [
        _field("Session ID", event.session_id),
        _field("Event", event.kind),
    ]
    if event.actor:
        fields.append(_field("User", event.actor))
    for label, value in (event.facts or {}).items():
        fields.append(_field(label, value))

    blocks: list[dict] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": header_text(event), "emoji": True},
        },
        {"type": "section", "fields": fields[:_MAX_FIELDS]},
    ]
    if event.error:
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Error:*\n```{_escape(truncate_error(event.error))}```",
                },
            }
        )
    if dashboard_url:
        blocks.append(
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Open CRM Dashboard"},
                        "url": dashboard_url,
                    }
                ],
            }
        )
    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"Environment: `{_escape(environment or 'unknown')}` | "
                        f"Tenant: `{_escape(event.tenant or 'unknown')}`"
                    ),
                }
            ],
        }
    )
    session = f" - Session {event.session_id}" if event.session_id else ""
    return {"text": _escape(_clip(f"{title}{session}", 300)), "blocks": blocks}
