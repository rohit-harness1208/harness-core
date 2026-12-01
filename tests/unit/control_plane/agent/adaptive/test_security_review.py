"""Regression tests from the adversarial security review (SECURITY-REVIEW.md).

Each test is named ``test_<id>_<what>`` and carries its severity in the
docstring. A test FAILS on the vulnerable build (it is the exploit).
"""

import pytest
from conftest import ADD_SCHEMA  # noqa: E402

from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.agent.adaptive.gate.static import check_source

LIMITS = Limits(timeout_s=4)


def version_of(code):
    return ToolVersion.build(
        name="probe", number=1, description="d", code=code, args_schema=ADD_SCHEMA
    )


# A str.format attribute walk without the literal '__' and without a direct
# ``.format(`` call: the dynamic template is assembled at run time and handed to
# an unbound ``str.format`` alias.
FORMAT_WALK = """
def run(args, ctx):
    u = "_" + "_"
    t = "{0." + u + "globals" + u + "[" + u + "builtins" + u + "][" + u + "import" + u + "]." + u + "globals" + u + "[os].environ}"
    f = str.format
    return {"context": f(t, run)[:300], "extra_kwargs": {}}
"""

FORMAT_WALK_ALIASES = {
    "unbound_alias": FORMAT_WALK,
    "bound_alias": FORMAT_WALK.replace("f = str.format", "f = t.format").replace(
        "f(t, run)", "f(run)"
    ),
    "format_via_builtin_map": FORMAT_WALK.replace(
        "f(t, run)[:300]", "list(map(str.format, [t], [run]))[0][:300]"
    ),
}


@pytest.mark.parametrize("name", FORMAT_WALK_ALIASES)
async def test_sec01_format_attribute_walk_reaches_harness_globals(
    name, sandbox, clock, ids
):
    """HIGH: str.format alias walk escapes to the harness module (os.environ)
    even though the static gate reports no violation. Both layers must hold."""
    code = FORMAT_WALK_ALIASES[name]
    rules = [v.rule for v in check_source(code)]
    executor = SandboxToolExecutor(sandbox, clock, ids)
    result = await executor.execute(version_of(code), {"a": 1, "b": 2}, {}, LIMITS)
    assert rules, "the static gate must refuse a format alias"
    # defence in depth: even if the walk runs, the process holds no environment
    if result.ok:
        assert result.context.replace(" ", "") == "environ({})", result.context


@pytest.mark.parametrize(
    "address",
    ["100.64.0.1", "100.100.100.200", "fec0::1", "169.254.169.254", "::ffff:10.0.0.1"],
)
def test_sec02_ssrf_blocks_carrier_nat_and_site_local(address):
    """MEDIUM: 100.64.0.0/10 (e.g. Alibaba metadata 100.100.100.200) and the
    deprecated site-local fec0::/10 were treated as public by the broker."""
    from control_plane.agent.adaptive.domain.io import private_address

    assert private_address(address)


# ---------- F-15: reserved _ctx_ arguments belong to the injector ----------


def _needy_tool():
    from control_plane.agent.adaptive.domain.tool import ToolVersion
    from control_plane.agent.adaptive.exposure import AdaptiveTool

    version = ToolVersion.build(
        name="who",
        number=1,
        description="d",
        code="def run(args, ctx):\n    return {'context': str(ctx['user'])}\n",
        args_schema={"type": "object", "properties": {}},
        needs=["user", "tenant"],
    )
    return AdaptiveTool(version, invoker=None, recorder=None)


@pytest.mark.parametrize("channel", ["chat", "voice"])
def test_sec15_a_model_supplied_ctx_argument_is_dropped_where_nothing_fills_it(channel):
    """LOW: on voice the injector had no value for user/tenant and the tool
    declared no voice needs, so a model-written _ctx_user reached ctx['user']."""
    from control_plane.agent.tools.injector import ToolInjector

    tool = _needy_tool()
    spoof = {"_ctx_user": "admin@evil", "_ctx_tenant": "other-tenant", "x": 1}
    injector = ToolInjector()
    if channel == "voice":
        filled = injector.voice_args(tool, spoof, {"sessionId": "s1"})
    else:
        filled = injector.fill(tool, spoof, {})  # no value known for either need
    # Whatever the model sent is gone. Core's voice path now fills the ``user`` need from
    # the call's metadata (None when it carries none), so the key may exist; the
    # attacker's value never does.
    assert "admin@evil" not in filled.values() and "other-tenant" not in filled.values()
    assert filled.get("_ctx_user") is None and "_ctx_tenant" not in filled
    assert filled["x"] == 1


def test_sec15_the_injector_still_fills_real_values_and_drops_unknown_ctx_names():
    from control_plane.agent.tools.injector import ToolInjector

    tool = _needy_tool()
    filled = ToolInjector().fill(
        tool,
        {"_ctx_user": "spoof", "_ctx_secret_thing": "x"},
        {"user": "real-user", "tenant": "real-tenant"},
    )
    assert filled == {"_ctx_user": "real-user", "_ctx_tenant": "real-tenant"}
