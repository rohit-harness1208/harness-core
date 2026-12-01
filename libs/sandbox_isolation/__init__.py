"""One definition of "an isolated container" for model-written Python.

Used by the draft sandbox (``control_plane.connectors.sandbox.docker_draft``),
by the isolated pure-tool runner and by the ``python_sandbox`` service's
``/execute_isolated`` endpoint, so the flags can not drift apart.
"""

from libs.sandbox_isolation.runner import (
    DEFAULT_IMAGE,
    LABEL,
    IsolationProfile,
    isolation_flags,
    run_script_isolated,
)

__all__ = [
    "DEFAULT_IMAGE",
    "IsolationProfile",
    "LABEL",
    "isolation_flags",
    "run_script_isolated",
]
