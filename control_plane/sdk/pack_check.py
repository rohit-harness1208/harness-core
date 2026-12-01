"""Load a pack the way startup does and report every problem at once.

::

    python -m control_plane.clients.check acme
    python -m control_plane.clients.check acme --path ../packs/acme   # pack kept elsewhere
    python -m control_plane.clients.check acme --json

Checks, in the order startup meets them (a failure in one never hides the
others): the pack is found; ``config.yaml`` validates (every bad key, with the
fix) and its ``sdk:`` range includes this core's; the files the config names
exist; the kernel resolves the chosen plugins; ``extensions.py`` imports and
registers without duplicates and each point's factory is callable; the starter
tools pass the same gate a tool the agent writes passes; the chat prompt
renders; and the pack imports nothing but ``control_plane.sdk``.

Errors fail the check (exit 1); warnings say what is quiet-by-default but
probably unfinished (no login domain, no users).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from control_plane.agent.adaptive import SeedCatalog
from control_plane.agent.domain.errors import UnknownPlugin
from control_plane.agent.kernel import AgentKernel
from control_plane.prompts.context import Channel
from control_plane.prompts.provider import BasePromptProvider
from control_plane.sdk import pack_audit
from control_plane.sdk.markdown_provider import MarkdownPromptProvider
from control_plane.sdk.testing import _forget_caches, scripted_services
from control_plane.tenancy.domain.extensions import DuplicateExtension
from control_plane.tenancy.domain.sdk_version import SDK_VERSION
from control_plane.tenancy.domain.user_directory import UserDirectory
from control_plane.tenancy.services.client_config import (
    ClientConfigError,
    build_client_config,
    read_config_data,
)
from control_plane.tenancy.services.extensions import load_extensions
from control_plane.tenancy.services.packs import (
    PackLocation,
    pack_location,
    pack_locations,
    register_pack,
    unregister_pack,
)

ERROR, WARNING = "error", "warning"


@dataclass(frozen=True)
class Finding:
    level: str
    where: str
    message: str
    fix: str = ""

    def __str__(self) -> str:
        text = f"{self.level.upper():7} {self.where}: {self.message}"
        return f"{text}\n        fix: {self.fix}" if self.fix else text


@dataclass
class Report:
    client: str
    findings: list[Finding] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)

    def add(self, level: str, where: str, message: str, fix: str = "") -> None:
        self.findings.append(Finding(level, where, message, fix))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        lines = [f"pack {self.client!r} (sdk {SDK_VERSION})"]
        lines += [f"  {fact}" for fact in self.facts]
        lines += [str(f) for f in self.findings]
        verdict = "OK" if self.ok else "FAILED"
        lines.append(
            f"{verdict}: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "client": self.client,
            "sdk": SDK_VERSION,
            "ok": self.ok,
            "facts": self.facts,
            "findings": [asdict(f) for f in self.findings],
        }


def _run(coro_factory: Callable[[], Any]) -> Any:
    """Run a coroutine from sync code, also when a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = asyncio.run(coro_factory())
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            box["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def locate(client: str, path: Path | None = None) -> PackLocation | None:
    """The pack ``client``: in ``clients/``, installed, or at ``path``."""
    if path is not None:
        path = Path(path).resolve()
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        return register_pack(client, path.name, path)
    return pack_location(client)


def check_pack(
    client: str, path: Path | None = None, *, instantiate: bool = False
) -> Report:
    """Every problem with pack ``client`` (at ``path`` when kept elsewhere).

    A pack given by ``path`` is known to the loaders only while the check runs.
    """
    try:
        return _check(client, path, instantiate)
    finally:
        if path is not None:
            unregister_pack(client)
            _forget_caches()


def _check(client: str, path: Path | None, instantiate: bool) -> Report:
    report = Report(client)
    location = locate(client, path)
    if location is None:
        known = ", ".join(sorted(pack_locations())) or "none"
        report.add(
            ERROR,
            "pack",
            f"no pack named {client!r} (known: {known})",
            f"create it with `python -m control_plane.clients.new {client}`, or pass "
            "--path to a pack kept elsewhere",
        )
        return report
    report.facts.append(f"found in {location.directory} ({location.origin})")

    config = _check_config(report, location)
    if config is not None:
        _check_files(report, location, config)
        _check_kernel(report, config)
    # Extensions load through the same config, so they wait for a valid one.
    registry = _check_extensions(report, location, instantiate) if config else None
    if config is not None and registry is not None:
        _check_seeds(report, registry, config)
        _check_prompts(report, registry, config)
        _check_users(report, registry)
    for violation in pack_audit.import_violations(
        location.directory, location.package, client=client
    ):
        report.add(
            ERROR, f"imports {violation.file}:{violation.line}", violation.message
        )
    return report


def _check_config(report: Report, location: PackLocation):
    from control_plane.tenancy.domain.sdk_version import (
        SdkIncompatible,
        check_sdk_compat,
    )

    data: Any = None
    try:
        data = read_config_data(location.config_path)
        config = build_client_config(
            data, source=str(location.config_path), expected_name=location.name
        )
    except ClientConfigError as exc:
        for problem in exc.problems or ():
            report.add(ERROR, f"config {problem.key}", problem.message, problem.fix)
        if not exc.problems:
            report.add(ERROR, "config", str(exc))
        raw = data if isinstance(data, dict) else {}
        try:  # the sdk range is worth reporting even when other keys are wrong
            if isinstance(raw.get("sdk"), str):
                check_sdk_compat(raw["sdk"], pack=f"pack {location.name!r}")
        except SdkIncompatible as sdk_exc:
            report.add(ERROR, "config sdk", str(sdk_exc))
        return None
    except OSError as exc:
        report.add(
            ERROR, "config", f"cannot read {location.config_path}: {exc}", "create it"
        )
        return None
    try:
        check_sdk_compat(config.sdk, pack=f"pack {config.name!r}")
    except SdkIncompatible as exc:
        report.add(ERROR, "config sdk", str(exc))
    if config.sdk is None:
        report.add(
            WARNING,
            "config sdk",
            "the pack does not declare the SDK versions it works with",
            f'add `sdk: ">={SDK_VERSION.rsplit(".", 1)[0]},<{int(SDK_VERSION[0]) + 1}"`',
        )
    if not config.login.domains:
        report.add(
            WARNING,
            "config login.domains",
            "no sign-in domain: nobody can sign in yet",
            "add a login domain when you wire SSO (see clients/README.md)",
        )
    report.facts.append(
        f"agent_runtime={config.agent_runtime} sandbox={config.sandbox} "
        + (
            f"adaptive=on (tool_store={config.adaptive.tool_store})"
            if config.adaptive_enabled
            else "adaptive=off"
        )
    )
    return config


def _check_files(report: Report, location: PackLocation, config) -> None:
    for key, value in (
        ("adaptive.seed_catalog", config.adaptive.seed_catalog),
        ("prompts.base", config.prompts.base),
    ):
        if value and not (location.directory / value).is_file():
            report.add(
                ERROR,
                f"config {key}",
                f"{value!r} does not exist under {location.directory}",
                "create the file or remove the key",
            )


def _check_kernel(report: Report, config) -> None:
    try:
        AgentKernel.from_config(config).check()
    except UnknownPlugin as exc:
        report.add(ERROR, "kernel", str(exc), "use one of the names listed")
    except Exception as exc:  # noqa: BLE001 - any import failure is a finding
        report.add(ERROR, "kernel", f"{type(exc).__name__}: {exc}")


def _check_extensions(report: Report, location: PackLocation, instantiate: bool):
    try:
        registry = load_extensions(location.name)
    except DuplicateExtension as exc:
        report.add(ERROR, "extensions", str(exc), "register each extension point once")
        return None
    except Exception as exc:  # noqa: BLE001
        report.add(
            ERROR,
            "extensions",
            f"loading extensions failed: {type(exc).__name__}: {exc}",
            "fix the import or register() error above",
        )
        return None
    points = registry.points()
    report.facts.append(
        "extension points: " + (", ".join(sorted(p.__name__ for p in points)) or "none")
    )
    for point, factory in points.items():
        if not isinstance(point, type) or not callable(factory):
            report.add(
                ERROR,
                f"extensions {getattr(point, '__name__', point)}",
                "register(point_class, factory): point must be a class and the "
                "factory a zero-argument callable",
            )
        elif instantiate:
            try:
                registry.get(point)
            except Exception as exc:  # noqa: BLE001
                report.add(
                    ERROR,
                    f"extensions {point.__name__}",
                    f"the factory failed: {type(exc).__name__}: {exc}",
                )
    return registry


def _check_seeds(report: Report, registry, config) -> None:
    catalog = registry.get(SeedCatalog, None)
    if catalog is None:
        report.facts.append("starter tools: none")
        return
    try:
        specs = list(catalog.tools(config.name))
    except Exception as exc:  # noqa: BLE001
        report.add(
            ERROR,
            "seeds",
            f"cannot read the starter tools: {type(exc).__name__}: {exc}",
            "the file must be a JSON list of tool specs (see seeds.json from the template)",
        )
        return
    rows = _run(lambda: scripted_services().seed_tenant(config.name, specs))
    for row in rows:
        if row["outcome"] == "rejected":
            detail = row.get("reason") or row.get("violations")
            report.add(
                ERROR,
                f"seeds {row['name']}",
                f"rejected by the gate: {detail}",
                "fix the tool code or its tests; a rejected seed is never served",
            )
    ok = sum(1 for r in rows if r["outcome"] != "rejected")
    report.facts.append(f"starter tools: {ok}/{len(rows)} pass the gate")


def _check_prompts(report: Report, registry, config) -> None:
    provider = registry.get(BasePromptProvider, None)
    if provider is None:
        report.add(ERROR, "prompts", "no prompt provider registered")
        return
    required = config.adaptive_enabled or isinstance(provider, MarkdownPromptProvider)
    try:
        ctx = provider.build_context("check-user", config.name, Channel.CHAT)
        text = provider.render("pre_call", ctx).text
        if not text.strip():
            raise ValueError("the rendered prompt is empty")
        report.facts.append(f"chat prompt renders ({len(text)} characters)")
    except Exception as exc:  # noqa: BLE001
        report.add(
            ERROR if required else WARNING,
            "prompts pre_call",
            f"the chat prompt does not render: {type(exc).__name__}: {exc}",
            "write prompts/base.md or fix the provider's render()",
        )


def _check_users(report: Report, registry) -> None:
    if UserDirectory not in registry:
        report.add(
            WARNING,
            "users",
            "no user directory: user lookups raise MissingExtension",
            "list `users.allow` in config.yaml or register a UserDirectory",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m control_plane.clients.check",
        description="Load a client pack the way startup does; report every problem.",
    )
    parser.add_argument(
        "client", help="client name (a folder of clients/ or an entry point)"
    )
    parser.add_argument(
        "--path", type=Path, help="the pack's folder, when kept elsewhere"
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--instantiate", action="store_true", help="also build every extension"
    )
    args = parser.parse_args(argv)
    report = check_pack(args.client, args.path, instantiate=args.instantiate)
    print(json.dumps(report.as_dict(), indent=2) if args.json else report.text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
