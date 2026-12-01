"""Usage metrics, scorecards, the HQ dashboards, run categories and feature
extraction.

The public entry point is ``Analytics``; the scorecard route also uses
``EMPTY_PERSONAL_METADATA``. The job subscriber (``subscribe_jobs``) is
imported from ``.jobs`` by ``wiring.py`` and is not re-exported here, so the
features this one reads (conversations) can import this package without
reaching its jobs layer.
"""

from control_plane.features.analytics.services.analytics import Analytics
from control_plane.features.analytics.services.scorecard import (
    EMPTY_PERSONAL_METADATA,
)

__all__ = ["EMPTY_PERSONAL_METADATA", "Analytics"]
