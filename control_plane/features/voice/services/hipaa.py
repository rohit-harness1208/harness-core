"""Whether a voice call turns VAPI's HIPAA mode on.

Copied from ``libs/feature_flagging/feature_flagging.py``
(``is_hipaa_compliance_enabled``, ``SIMULATION_EXECUTION_TYPE``). Changes:
``ENVIRONMENT`` is read through Settings (``voice.environment``, raw, as the old
``os.environ.get``).
"""

from typing import Optional

from control_plane.config import get_settings

SIMULATION_EXECUTION_TYPE = "simulation"


def is_hipaa_compliance_enabled(execution_type: Optional[str]) -> bool:
    """Whether VAPI's ``compliancePlan.hipaaEnabled`` should be on for this call.

    Defaults to True (HIPAA on) for every real call. Only turned off when
    ``execution_type`` (sent by the client on the ``POST /api/call/web``
    ``assistant`` payload) marks this as a sim/eval run, and only in the dev
    environment: outside dev, HIPAA can never be turned off by this flag,
    whatever a caller sends.
    """
    if execution_type != SIMULATION_EXECUTION_TYPE:
        return True
    return get_settings().voice.environment != "dev"
