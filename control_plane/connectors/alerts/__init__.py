"""Alert source socket. Plugs live in the client packs that have their own system."""

from control_plane.connectors.alerts.base import AlertSource, PollPageResult

__all__ = ["AlertSource", "PollPageResult"]
