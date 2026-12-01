"""F-14: adaptive pure tools run in their own isolated container, not in the shared
executor whose children see DATABASE_* and have network. The flag tests are pure;
the live tests run the real runner when docker and the image are available."""

import json
import shutil
import subprocess

import httpx
import pytest

from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.config.settings import load_settings
from control_plane.connectors.sandbox import isolated
from control_plane.connectors.sandbox.docker_draft import DockerDraftSandbox
from control_plane.connectors.sandbox.executor import ExecutorSandbox
from control_plane.connectors.sandbox.isolated import (
    DockerIsolatedSandbox,
    ServiceIsolatedSandbox,
    pure_runner_from_settings,
)
from libs.sandbox_isolation.runner import (
    IsolationProfile,
    isolation_flags,
    run_script_isolated,
)

IMAGE = "python:3.11-slim"


def docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", IMAGE],
            capture_output=True,
            timeout=20,
        )
    except Exception:
        return False
    return out.returncode == 0


needs_docker = pytest.mark.skipif(
    not docker_ready(), reason="docker or the python:3.11-slim image is not available"
)


def pairs(flags):
    return list(zip(flags, flags[1:]))


def test_flags_are_the_hardened_set_and_carry_no_environment_by_default():
    flags = isolation_flags("n")
    joined = " ".join(flags)
    assert ("--network", "none") in pairs(flags)
    assert "--read-only" in flags
    assert ("--cap-drop", "ALL") in pairs(flags)
    assert ("--security-opt", "no-new-privileges") in pairs(flags)
    assert ("--user", "10001:10001") in pairs(flags)
    assert ("--label", "harness=1") in pairs(flags)
    assert "--pids-limit" in flags and "--memory" in flags and "--cpus" in flags
    assert "noexec" in joined
    env = [v for f, v in pairs(flags) if f == "-e"]
    assert sorted(env) == ["HOME=/tmp", "PYTHONDONTWRITEBYTECODE=1"]
    assert "DATABASE" not in joined
    assert "--privileged" not in flags and "-v" not in flags and "--volume" not in flags


def test_only_declared_environment_is_added():
    flags = isolation_flags("n", IsolationProfile(env={"TOOL_FLAG": "1"}))
    assert ("-e", "TOOL_FLAG=1") in pairs(flags)


def test_the_draft_sandbox_uses_the_same_flags():
    draft = DockerDraftSandbox()
    assert draft.flags("n") == isolation_flags(
        "n", IsolationProfile(labels=("harness=1",))
    )
    custom = DockerDraftSandbox(memory="96m", pids=32, extra_labels=("x=1",))
    assert ("--memory", "96m") in pairs(custom.flags("n"))
    assert ("--label", "x=1") in pairs(custom.flags("n"))


def test_the_runner_choice_follows_the_setting(monkeypatch):
    def pick(value):
        monkeypatch.setenv("ADAPTIVE_PURE_RUNNER", value)
        monkeypatch.setattr(isolated, "get_settings", load_settings)
        return pure_runner_from_settings()

    monkeypatch.delenv("ADAPTIVE_PURE_RUNNER", raising=False)
    monkeypatch.setattr(isolated, "get_settings", load_settings)
    assert isinstance(pure_runner_from_settings(), ServiceIsolatedSandbox)  # default
    assert isinstance(pick("isolated_docker"), DockerIsolatedSandbox)
    assert "@sha256:" in pick("isolated_docker").image
    assert isinstance(pick("executor"), ExecutorSandbox)
    with pytest.raises(ValueError):
        pick("nonsense")


def test_the_adaptive_add_on_wires_the_isolated_runner_not_the_shared_executor():
    import inspect

    from control_plane.agent.runtime import adaptive_wiring

    source = inspect.getsource(adaptive_wiring.default_services)
    assert "pure_runner_from_settings()" in source
    assert "KernelSandbox()" not in source


async def test_the_service_runner_calls_execute_isolated_with_the_secret(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["token"] = request.headers.get("x-sandbox-token")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"exit_code": 0, "output": "fine"})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        isolated.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setenv("SANDBOX_SHARED_SECRET", "s3cret-value-123")
    monkeypatch.setattr(isolated, "get_settings", load_settings)
    code, out = await ServiceIsolatedSandbox("http://svc").run("print(1)", timeout=3)
    assert (code, out) == (0, "fine")
    assert seen["path"] == "/execute_isolated"  # never the pooled /execute
    assert seen["token"] == "s3cret-value-123"
    assert seen["body"] == {"code": "print(1)", "timeout": 3}


@pytest.mark.parametrize("status", [401, 404, 500])
async def test_the_service_runner_fails_closed_without_leaking_text(
    monkeypatch, status
):
    real = httpx.AsyncClient
    monkeypatch.setattr(
        isolated.httpx,
        "AsyncClient",
        lambda **kw: real(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    status, text="Traceback /app/x.py DB_PASS=hunter2"
                )
            ),
            **kw,
        ),
    )
    code, out = await ServiceIsolatedSandbox("http://svc").run("1", timeout=3)
    assert code == 1 and "hunter2" not in out and "Traceback" not in out


async def test_no_docker_fails_closed_never_on_the_host():
    code, out = await run_script_isolated(
        "print('hi')", docker="/nonexistent/docker", timeout=3
    )
    assert code == 1 and "cannot start docker" in out


# ---------- live: the real container ----------

PROBE = r"""
import os, socket, json, sys
out = {}
out["uid"] = os.getuid()
out["env"] = sorted(os.environ)
try:
    s = socket.create_connection(("1.1.1.1", 53), timeout=2); out["net"] = "connected"
except OSError as e:
    out["net"] = "blocked"
try:
    open("/etc/harness_write_test", "w").write("x"); out["rootfs"] = "writable"
except OSError:
    out["rootfs"] = "read-only"
try:
    open("/tmp/ok", "w").write("x"); out["tmp"] = "writable"
except OSError:
    out["tmp"] = "no"
try:
    import subprocess
    out["exec_tmp"] = "ran"
    open("/tmp/x.sh", "w").write("#!/bin/sh\necho hi"); os.chmod("/tmp/x.sh", 0o755)
    r = subprocess.run(["/tmp/x.sh"], capture_output=True); out["exec_tmp"] = "ran" if r.returncode == 0 else "noexec"
except Exception:
    out["exec_tmp"] = "noexec"
out["db_env"] = [k for k in os.environ if k.startswith("DATABASE")]
print("RESULT " + json.dumps(out))
"""


@needs_docker
async def test_live_container_has_no_network_env_or_writable_root(monkeypatch):
    monkeypatch.setenv("DATABASE_PASSWORD", "canary-db-password")
    monkeypatch.setenv("DATABASE_HOST", "db.internal")
    code, output = await DockerIsolatedSandbox(image=IMAGE).run(PROBE, timeout=20)
    line = next(x for x in output.splitlines() if x.startswith("RESULT "))
    result = json.loads(line[7:])
    assert code == 0, output
    assert result["uid"] == 10001
    assert result["net"] == "blocked"
    assert result["rootfs"] == "read-only"
    assert result["exec_tmp"] == "noexec"
    assert result["db_env"] == []
    assert "canary-db-password" not in output
    assert set(result["env"]) <= {
        "PATH",
        "HOME",
        "PYTHONDONTWRITEBYTECODE",
        "LANG",
        "GPG_KEY",
        "PYTHON_VERSION",
        "PYTHON_SHA256",
        "PYTHON_PIP_VERSION",
        "PYTHON_SETUPTOOLS_VERSION",
        "PYTHON_GET_PIP_URL",
        "PYTHON_GET_PIP_SHA256",
        "HOSTNAME",
    }


@needs_docker
async def test_live_limits_and_cleanup():
    flood = "import threading, time\nfor i in range(400):\n    threading.Thread(target=time.sleep, args=(5,)).start()\n"
    code, output = await run_script_isolated(flood, image=IMAGE, timeout=15)
    assert code != 0  # the pids limit stopped the fork/thread bomb
    spin = "while True: pass"
    code, output = await run_script_isolated(spin, image=IMAGE, timeout=2)
    assert code == 1 and "timed out" in output
    left = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            "label=harness=1",
            "--filter",
            "name=harness-pure-",
        ],
        capture_output=True,
        text=True,
    ).stdout.split()
    assert left == []  # every container of ours is gone


@needs_docker
async def test_live_a_real_adaptive_tool_runs_end_to_end(clock, ids):
    version = ToolVersion.build(
        name="adder",
        number=1,
        description="adds",
        code="def run(args, ctx):\n    return {'context': str(args['a'] + args['b'])}\n",
        args_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        },
    )
    executor = SandboxToolExecutor(DockerIsolatedSandbox(image=IMAGE), clock, ids)
    result = await executor.execute(version, {"a": 2, "b": 3}, {}, Limits(timeout_s=20))
    assert result.ok, result
    assert result.context == "5"
