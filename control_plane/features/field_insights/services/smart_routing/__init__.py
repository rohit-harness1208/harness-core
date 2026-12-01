"""Smart Routing service layer.

Houses the tenant-agnostic services that enrich provider output into the
``map_card`` payloads. :class:`~smart_routing.services.google_routing_service.GoogleRoutingService`
is the **only** module that talks to Google Maps Platform.

Copied from ``smart_routing/services/__init__.py``.
"""
