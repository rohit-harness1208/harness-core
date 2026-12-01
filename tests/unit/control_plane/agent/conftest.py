"""Agent harness tests read settings live.

The copied tests set environment variables (``ENVIRONMENT``,
``OPENAI_ENDPOINT_GPT_5_2``, ...) inside each test, after earlier code may have
cached ``Settings``; the copies read Settings, so each module's
``get_settings`` here loads them fresh from the current environment, as the
old ``os.getenv`` reads did. Tenant context, extensions and the agent kernel
are rebuilt per test for the same reason.

The test process runs as a tenant that is no client (``test-tenant``), so its
kernel cannot be built from a ``config.yaml``: the tool registry sees no
enabled builtin tools unless a test says otherwise.
"""

import pytest

from control_plane.agent.kernel import current_kernel
from control_plane.agent.tools import registry
from control_plane.config import load_settings
from control_plane.tenancy import get_extensions

MODULES = (
    "control_plane.agent.runtime.base",
    "control_plane.agent.reasoning",
    "control_plane.agent.session.redis_stream",
    "control_plane.connectors.sandbox.executor",
    "control_plane.features.conversations.services.chat_turn",
    "control_plane.features.conversations.services.workflow",
    "control_plane.features.conversations.services.session_title",
)


@pytest.fixture(autouse=True)
def _live_settings(monkeypatch):
    for module in MODULES:
        monkeypatch.setattr(f"{module}.get_settings", load_settings)
    get_extensions.cache_clear()
    current_kernel.cache_clear()
    yield
    get_extensions.cache_clear()
    current_kernel.cache_clear()


@pytest.fixture(autouse=True)
def _no_builtin_tools(monkeypatch):
    monkeypatch.setattr(registry, "enabled_builtins", dict)
