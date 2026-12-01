"""The old repository modules' functions, one transaction each.

Copied code called ``libs.database.<x>_repository.<fn>(...)``, a function that
opened and committed its own session. Each module here keeps those names (so the
copies change one import line, and tests patch the same names) and runs the
repository method in its own ``transaction()``: same answers, same commit point.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from control_plane.database import engine


def one_transaction(repository: type, name: str) -> Callable[..., Any]:
    """``repository(session).<name>(...)`` inside a fresh ``transaction()``."""
    method = getattr(repository, name)

    @wraps(method)
    def call(*args: Any, **kwargs: Any) -> Any:
        with engine.transaction() as session:
            return getattr(repository(session), name)(*args, **kwargs)

    return call
