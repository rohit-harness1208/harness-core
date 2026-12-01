"""Moved to control_plane.database.base; re-exported until the refactor ships."""

from control_plane.database.base import Base, BusinessKeyBase

__all__ = ["Base", "BusinessKeyBase"]
