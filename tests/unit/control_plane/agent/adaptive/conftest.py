"""Fixtures of the adaptive harness tests: virtual clock, sequential ids, a
no-Docker sandbox, in-memory store and the wired services. No network."""

from types import SimpleNamespace

import pytest

from control_plane.agent.adaptive.design import UI_MODES
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.services import AdaptiveServices
from control_plane.agent.adaptive.store import MemoryToolStore
from control_plane.agent.adaptive.system import DenyAllApprover
from control_plane.agent.adaptive.testing import FakeClock, FakeSandbox, SequentialIds

ADD_CODE = (
    "def run(args, ctx):\n"
    "    return {'context': str(args['a'] + args['b']), 'extra_kwargs': {}}\n"
)
ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def add_spec(name="add_numbers", **overrides):
    """A valid ``create`` request (adds two integers)."""
    spec = {
        "op": "create",
        "name": name,
        "description": "Add two integers.",
        "args_schema": ADD_SCHEMA,
        # a different name gets different code: a second tool with the same code is
        # refused as a duplicate (see test_adaptive_weak_models)
        "code": ADD_CODE if name == "add_numbers" else ADD_CODE + f"# {name}\n",
        "tests": [
            {"name": "adds", "args": {"a": 1, "b": 2}, "expect": {"context": "3"}}
        ],
    }
    spec.update(overrides)
    return spec


#: the canonical UI tool a model writes for itself (also the prompt's example):
#: one tool, every card operation is an argument, the result is the output contract
UI_TOOL_CODE = (
    "def run(args, ctx):\n"
    "    card = args['id']\n"
    "    if args.get('close'):\n"
    "        ui = {'close': card}\n"
    "    elif args.get('patches'):\n"
    "        ui = {'artifact_id': card, 'patches': args['patches']}\n"
    "    else:\n"
    "        ui = {'artifact_id': card, 'kind': args.get('kind', 'html'), 'source': args['source']}\n"
    "    return {'context': 'card ' + card, 'extra_kwargs': {'ui_artifact': ui}}\n"
)
UI_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "kind": {"type": "string", "enum": ["html", "react"], "default": "html"},
        "source": {"type": "string"},
        "patches": {"type": "array"},
        "close": {"type": "boolean"},
    },
    "required": ["id"],
}


def ui_tool_spec(name="show_card", **overrides):
    """A valid ``create`` request for the canonical UI tool."""
    spec = {
        "op": "create",
        "name": name,
        "description": "Show, patch or close a card.",
        "args_schema": UI_TOOL_SCHEMA,
        "code": UI_TOOL_CODE,
        "capabilities": ["ui.html", "ui.react"],
        "tests": [
            {
                "name": "shows",
                "args": {"id": "demo", "source": "<p>hello</p>"},
                "expect": {"contains": "card demo"},
            }
        ],
    }
    spec.update(overrides)
    return spec


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def ids():
    return SequentialIds()


@pytest.fixture
def scope():
    return Scope("tenant-a", "user-1")


@pytest.fixture
def sandbox():
    return FakeSandbox()


@pytest.fixture
def services(clock, ids, sandbox):
    return AdaptiveServices(
        store=MemoryToolStore(clock),
        executor=SandboxToolExecutor(sandbox, clock, ids),
        clock=clock,
        ids=ids,
        approver=DenyAllApprover(),
        ui_modes=UI_MODES,
    )


@pytest.fixture
def context():
    return SimpleNamespace(tenant_id="tenant-a", user_id="user-1", run_id="run-1")


@pytest.fixture
def belt(services, context):
    return services.toolbelt(context)


@pytest.fixture
def forge(belt):
    return belt.forge_tool.forge


def pytest_configure(config):
    """Coroutine tests here need no marker: asyncio auto mode (the repo sets it
    in ``src/pyproject.toml``, which is not the rootdir ini when pytest is run
    on ``../tests`` from ``src/``)."""
    config.option.asyncio_mode = "auto"
