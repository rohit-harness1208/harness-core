"""The few environment reads and writes that are not Settings fields.

``config/`` is the one place that touches ``os.environ``. Besides the typed
Settings, three tools need it:

- ``client_config_environ``: the ``CLIENT_CONFIG__<KEY>`` variables, the
  deployment layer of a client pack's config (``tenancy.services.client_config``);
- ``set_env_defaults``: what the pack CLIs set before importing the sdk, which
  reads Settings at import (``ENVIRONMENT`` and ``TENANT_NAME`` are required);
- ``env_override``: pack tests run "as" one tenant for a block.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

CLIENT_CONFIG_PREFIX = "CLIENT_CONFIG__"


def client_config_environ() -> dict[str, str]:
    """Every ``CLIENT_CONFIG__*`` variable of this process."""
    return {k: v for k, v in os.environ.items() if k.startswith(CLIENT_CONFIG_PREFIX)}


def set_env_defaults(**values: str) -> None:
    """Set each variable unless the process already has it."""
    for key, value in values.items():
        os.environ.setdefault(key, value)


@contextmanager
def env_override(**values: str | None) -> Iterator[None]:
    """Set (or, for ``None``, remove) variables for the block, then restore."""
    saved = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def env_value(name: str) -> str | None:
    return os.environ.get(name)
