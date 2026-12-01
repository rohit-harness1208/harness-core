"""Security review regressions for the sandbox service and executor errors."""

import base64
import io
import tarfile

from control_plane.agent.adaptive.domain.report import Limits
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.executor import SandboxToolExecutor
from control_plane.connectors.sandbox.base import Sandbox


def _tar(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for info, data in members:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return base64.b64encode(buffer.getvalue()).decode()


def test_sec11_sandbox_service_tar_extraction_refuses_traversal_and_links(tmp_path):
    """HIGH: /execute extracted a client tar with the 'fully_trusted' filter (a
    ``../`` member or a symlink wrote outside the staging dir, on the service host)."""
    from python_sandbox.main import extract_data_tar

    target = tmp_path / "stage"
    target.mkdir()
    evil = tarfile.TarInfo("../escaped.txt")
    evil.size = 4
    link = tarfile.TarInfo("link")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc"
    extract_data_tar(_tar([(evil, b"evil")]), str(target))
    extract_data_tar(_tar([(link, None)]), str(target))
    assert not (tmp_path / "escaped.txt").exists()
    assert not (target / "link").is_symlink()


class LeakySandbox(Sandbox):
    name = "leaky"

    async def run(self, code, **kwargs):
        return 1, (
            "Sandbox service error: 500 - Traceback ... File "
            "/app/python_sandbox/main.py ... host http://10.0.3.7:8001 "
            "DATABASE_PASSWORD=hunter2hunter2"
        )


async def test_sec12_sandbox_service_errors_do_not_reach_the_model(clock, ids):
    """LOW: the sandbox service's raw error text (internal hosts, paths, traces)
    was returned in the tool error shown to the model."""
    executor = SandboxToolExecutor(LeakySandbox(), clock, ids)
    version = ToolVersion.build(
        name="probe",
        number=1,
        description="d",
        code="def run(args, ctx):\n    return {'context': 'x'}\n",
        args_schema={"type": "object", "properties": {}},
    )
    result = await executor.execute(version, {}, {}, Limits(timeout_s=2))
    assert not result.ok
    text = result.error.message + result.error.hint
    for secret in ("10.0.3.7", "hunter2", "/app/python_sandbox", "Traceback"):
        assert secret not in text
