"""WriteTransport — how a tenant's post-call WRITE goes out (vs. read).

Reads and writes can diverge per tenant: reads are Salesforce-direct (OAuth), but
writes may go through a different service with its own URL + auth (e.g. a partner
integration layer that holds write access). This descriptor captures that as data:

- ``envelope`` — how the built composite is wrapped on the wire:
    * ``"composite"`` → Salesforce ``{allOrNone, compositeRequest:[{method,url,…}]}``
    * ``"signal"``    → ``{session_id,…, call_objects:[{type,referenceId,body}]}``
- ``auth``     — ``{"mechanism": "oauth"}`` (Bearer over the read connection) or
                 ``{"mechanism": "api_key", "header": "x-api-key", "key": "…"}``
- ``url``      — write endpoint (None → reuse the read connection's composite endpoint)

The default (no tenant config) is Salesforce composite over OAuth — the read path.

Copied from ``integrations/v2/domain/models/write_transport.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WriteTransport:
    envelope: str = "composite"
    auth: dict = field(default_factory=lambda: {"mechanism": "oauth"})
    url: str | None = None
    # Optional body-integrity checksum the broker requires, as data — e.g. ClientA's
    # External: {"algorithm":"sha256","header":"X-Content-SHA256","encoding":"hex"}.
    # None → no checksum header. The header NAME (broker-specific) lives here, not
    # in the writer, so the transport stays generic.
    checksum: dict | None = None

    @property
    def mechanism(self) -> str:
        return (self.auth or {}).get("mechanism", "oauth")
