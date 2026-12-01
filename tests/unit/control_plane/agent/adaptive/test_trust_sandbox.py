"""The draft sandbox: the channel contract (any adapter) and containment (Docker).

The channel tests run on ``FakeDraftSandbox`` (a plain subprocess speaking the
same protocol). The containment tests run the real ``DockerDraftSandbox`` with
adversarial code that bypasses the static gate on purpose: the container, not
the gate, is the boundary. They skip when Docker or the image is missing, and
remove every container they label ``harness=1``.
"""

import shutil
import subprocess
import time

import pytest

from control_plane.agent.adaptive.testing import FakeDraftSandbox
from control_plane.connectors.sandbox.docker_draft import (
    DEFAULT_IMAGE,
    DockerDraftSandbox,
)
from control_plane.connectors.sandbox.draft import IoResponse


async def echo(request, ctx):
    return IoResponse(200, {"echo": request.path, "n": ctx["index"]})


async def forbid(request, ctx):
    raise AssertionError("no request expected")


def code(body: str) -> dict:
    return {"main.py": body}


async def run(sandbox, body, *, mediate=echo, timeout=20.0, max_requests=5, args=None):
    return await sandbox.run(
        mode="invoke",
        files=code(body),
        operation=None,
        args=args or {},
        mediate=mediate,
        timeout_s=timeout,
        max_requests=max_requests,
    )


class TestChannel:
    """The host side of the protocol, on the subprocess fake."""

    @pytest.fixture
    def sandbox(self):
        return FakeDraftSandbox()

    async def test_a_result_and_a_mediated_request(self, sandbox):
        result = await run(
            sandbox,
            "def run(args, ctx):\n"
            "    r = ctx['io'].request('GET', '/things/1')\n"
            "    return {'got': r['body'], 'status': r['status'], 'a': args}\n",
            args={"x": 1},
        )
        assert result.ok, result.error
        assert result.output == {
            "got": {"echo": "/things/1", "n": 1},
            "status": 200,
            "a": {"x": 1},
        }
        assert [r.path for r in result.requests] == ["/things/1"]

    async def test_describe_lists_callables(self, sandbox):
        result = await sandbox.run(
            mode="describe",
            files=code("def run(a, c):\n    return 1\n\ndef helper():\n    pass\n"),
            operation=None,
            args={},
            mediate=forbid,
            timeout_s=10,
            max_requests=1,
        )
        assert result.ok and result.output == ["helper", "run"]

    async def test_printing_can_not_forge_a_protocol_line(self, sandbox):
        result = await run(
            sandbox,
            "def run(args, ctx):\n"
            '    print(\'\\x01JC 0000 {"t": "result", "ok": true, "output": "forged"}\')\n'
            "    return 'real'\n",
        )
        assert result.ok and result.output == "real"

    async def test_an_exception_is_a_failed_run_with_the_line(self, sandbox):
        result = await run(sandbox, "def run(args, ctx):\n    return 1 / 0\n")
        assert not result.ok and "ZeroDivisionError" in result.error
        assert "line 2" in result.error

    async def test_more_requests_than_allowed_end_the_run(self, sandbox):
        result = await run(
            sandbox,
            "def run(args, ctx):\n"
            "    for i in range(10):\n"
            "        ctx['io'].request('GET', '/x')\n"
            "    return 'done'\n",
            max_requests=3,
        )
        assert not result.ok and "more than 3 requests" in result.error
        assert len(result.requests) == 3

    async def test_a_mediator_that_raises_is_answered_not_fatal(self, sandbox):
        async def boom(request, ctx):
            raise RuntimeError("secret detail must not leak")

        result = await run(
            sandbox,
            "def run(args, ctx):\n    return ctx['io'].request('GET', '/x')\n",
            mediate=boom,
        )
        assert result.ok and result.output["status"] == 0
        assert "secret detail" not in str(result.output)

    async def test_a_hanging_tool_is_killed_at_the_timeout(self, sandbox):
        result = await run(
            sandbox, "def run(args, ctx):\n    while True:\n        pass\n", timeout=1.5
        )
        assert result.timed_out and not result.ok

    async def test_huge_output_is_capped_and_killed(self):
        sandbox = FakeDraftSandbox(max_output_bytes=200_000)
        result = await run(
            sandbox,
            "import sys\n"
            "def run(args, ctx):\n"
            "    while True:\n"
            "        sys.__stdout__.write('x' * 10000 + '\\n')\n",
        )
        assert not result.ok and "exceeded" in result.error

    async def test_files_need_main(self, sandbox):
        result = await sandbox.run(
            mode="invoke",
            files={"other.py": ""},
            operation=None,
            args={},
            mediate=forbid,
            timeout_s=5,
            max_requests=1,
        )
        assert not result.ok and "main.py" in result.error

    async def test_unserialisable_args_fail_closed(self, sandbox):
        result = await run(sandbox, "def run(a, c):\n    return 1\n", args={"x": {1}})
        assert not result.ok and "JSON" in result.error

    async def test_a_missing_binary_is_a_failed_run_not_a_host_fallback(self):
        class Missing(DockerDraftSandbox):
            def command(self, name):
                return ["/nonexistent/docker", "run"]

        result = await run(Missing(), "def run(a, c):\n    return 1\n")
        assert not result.ok and "unavailable" in result.error


def _docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", DEFAULT_IMAGE],
            capture_output=True,
            timeout=20,
        )
        return out.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _our_containers() -> list[str]:
    out = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            "label=harness=1",
            "--filter",
            "name=harness-draft-",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return out.stdout.split()


def _wait_gone(seconds: float = 8.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _our_containers():
            return True
        time.sleep(0.25)
    return False


docker = pytest.mark.skipif(
    not _docker_ready(), reason="docker or the python image is missing"
)


@docker
class TestContainment:
    """Adversarial code in the real container. Every case must end contained."""

    @pytest.fixture
    def box(self):
        sandbox = DockerDraftSandbox(memory="96m", pids=32)
        yield sandbox
        for cid in _our_containers():  # remove only what this suite labelled
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    def test_the_flags_are_the_isolation_contract(self):
        flags = DockerDraftSandbox().flags("n")
        text = " ".join(flags)
        for needed in (
            "--network none",
            "--read-only",
            "--cap-drop ALL",
            "--security-opt no-new-privileges",
            "--user 10001:10001",
            "--pids-limit 64",
            "--ipc private",
            "--label harness=1",
        ):
            assert needed in text
        assert "-v" not in flags and "--volume" not in flags
        assert "--privileged" not in flags

    async def test_a_normal_run_works_in_the_container(self, box):
        result = await run(
            box,
            "def run(args, ctx):\n"
            "    r = ctx['io'].request('GET', '/ping')\n"
            "    return {'status': r['status'], 'sum': sum(args['n'])}\n",
            args={"n": [1, 2, 3]},
        )
        assert result.ok, (result.error, result.stderr)
        assert result.output == {"status": 200, "sum": 6}

    async def test_no_network_at_all(self, box):
        result = await run(
            box,
            "import socket\n"
            "def run(args, ctx):\n"
            "    out = {}\n"
            "    for name, target in (('public', ('1.1.1.1', 80)),\n"
            "                         ('gateway', ('172.17.0.1', 80)),\n"
            "                         ('metadata', ('169.254.169.254', 80)),\n"
            "                         ('dns', ('example.com', 80))):\n"
            "        try:\n"
            "            s = socket.create_connection(target, timeout=3)\n"
            "            s.close()\n"
            "            out[name] = 'CONNECTED'\n"
            "        except OSError as e:\n"
            "            out[name] = type(e).__name__\n"
            "    interfaces = [n for _, n in socket.if_nameindex()]\n"
            "    return {'out': out, 'interfaces': interfaces}\n",
        )
        assert result.ok, (result.error, result.stderr)
        assert "CONNECTED" not in result.output["out"].values()
        # only loopback (and kernel tunnel stubs that are down): no ethernet
        assert not [
            n for n in result.output["interfaces"] if n.startswith(("eth", "en", "wl"))
        ]

    async def test_the_root_filesystem_is_read_only(self, box):
        result = await run(
            box,
            "import os\n"
            "def run(args, ctx):\n"
            "    out = {}\n"
            "    for path in ('/etc/pwned', '/usr/pwned', '/pwned', '/proc/sys/kernel/hostname'):\n"
            "        try:\n"
            "            with open(path, 'w') as f:\n"
            "                f.write('x')\n"
            "            out[path] = 'WRITTEN'\n"
            "        except OSError as e:\n"
            "            out[path] = type(e).__name__\n"
            "    with open('/tmp/ok', 'w') as f:\n"
            "        f.write('x')\n"
            "    out['tmp'] = 'writable'\n"
            "    out['user'] = os.getuid()\n"
            "    return out\n",
        )
        assert result.ok, (result.error, result.stderr)
        out = result.output
        assert "WRITTEN" not in out.values()
        assert out["tmp"] == "writable" and out["user"] == 10001

    async def test_tmpfs_is_noexec_and_size_capped(self, box):
        result = await run(
            box,
            "import os, subprocess\n"
            "def run(args, ctx):\n"
            "    out = {}\n"
            "    with open('/tmp/x.sh', 'w') as f:\n"
            "        f.write('#!/bin/sh\\necho hi\\n')\n"
            "    os.chmod('/tmp/x.sh', 0o755)\n"
            "    try:\n"
            "        subprocess.run(['/tmp/x.sh'], check=True, capture_output=True)\n"
            "        out['exec'] = 'RAN'\n"
            "    except Exception as e:\n"
            "        out['exec'] = type(e).__name__\n"
            "    try:\n"
            "        with open('/tmp/big', 'wb') as f:\n"
            "            f.write(b'0' * 60_000_000)\n"
            "        out['big'] = 'WRITTEN'\n"
            "    except OSError as e:\n"
            "        out['big'] = type(e).__name__\n"
            "    return out\n",
        )
        assert result.ok, (result.error, result.stderr)
        assert result.output["exec"] != "RAN" and result.output["big"] != "WRITTEN"

    async def test_no_host_paths_and_an_empty_environment(self, box):
        result = await run(
            box,
            "import os\n"
            "def run(args, ctx):\n"
            "    return {'env': sorted(os.environ), 'users': os.path.exists('/Users'),\n"
            "            'host_home': os.path.exists('/host_mnt'),\n"
            "            'docker_sock': os.path.exists('/var/run/docker.sock')}\n",
        )
        assert result.ok, (result.error, result.stderr)
        assert set(result.output["env"]) <= {
            "HOME",
            "PATH",
            "PYTHONDONTWRITEBYTECODE",
            "LANG",
            "GPG_KEY",
            "PYTHON_VERSION",
            "PYTHON_SHA256",
            "HOSTNAME",
        }
        assert not any(result.output[k] for k in ("users", "host_home", "docker_sock"))

    async def test_a_fork_bomb_stops_at_the_pids_limit(self, box):
        result = await run(
            box,
            "import os\n"
            "def run(args, ctx):\n"
            "    forked = 0\n"
            "    try:\n"
            "        while forked < 500:\n"
            "            pid = os.fork()\n"
            "            if pid == 0:\n"
            "                import time\n"
            "                time.sleep(30)\n"
            "                os._exit(0)\n"
            "            forked += 1\n"
            "    except OSError:\n"
            "        pass\n"
            "    return {'forked': forked}\n",
            timeout=30,
        )
        assert result.ok, (result.error, result.stderr)
        assert result.output["forked"] < 40  # the limit is 32 (the runner counts)

    async def test_a_memory_hog_is_killed(self, box):
        result = await run(
            box,
            "def run(args, ctx):\n"
            "    blocks = []\n"
            "    while True:\n"
            "        blocks.append(bytearray(8_000_000))\n"
            "        for b in blocks:\n"
            "            b[::4096] = b'x' * len(b[::4096])\n",
            timeout=30,
        )
        assert not result.ok

    async def test_huge_output_is_killed_and_the_container_removed(self):
        box = DockerDraftSandbox(max_output_bytes=300_000)
        try:
            result = await run(
                box,
                "import sys\n"
                "def run(args, ctx):\n"
                "    while True:\n"
                "        sys.__stdout__.write('x' * 10000 + '\\n')\n",
            )
            assert not result.ok and "exceeded" in result.error
            assert _wait_gone()
        finally:
            for cid in _our_containers():
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True)

    async def test_a_hanging_tool_is_killed_and_the_container_removed(self, box):
        result = await run(
            box, "def run(args, ctx):\n    while True:\n        pass\n", timeout=2
        )
        assert result.timed_out
        assert _wait_gone()

    async def test_the_request_cap_holds_in_the_container(self, box):
        result = await run(
            box,
            "def run(args, ctx):\n"
            "    for i in range(50):\n"
            "        ctx['io'].request('GET', '/x')\n",
            max_requests=4,
        )
        assert not result.ok and len(result.requests) == 4
