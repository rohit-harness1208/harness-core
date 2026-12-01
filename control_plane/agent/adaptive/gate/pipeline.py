"""``DefaultGate``: contract, static, policy, then the declared tests.

Order matters and fails closed: nothing runs until the cheap pure checks pass
(so code that fails them never reaches the sandbox), and a version serves only
if every declared test passes through the same ``Invoker`` a live call uses.
All violations of the pure stages are reported together so the author can fix
them in one round.
"""

from __future__ import annotations

import asyncio
from typing import Callable, Optional

from control_plane.agent.adaptive.domain.capability import Capability
from control_plane.agent.adaptive.domain.checks import check_expectation
from control_plane.agent.adaptive.domain.policy import PolicyEngine
from control_plane.agent.adaptive.domain.report import GateReport, TestResult, Violation
from control_plane.agent.adaptive.domain.schema import validate_instance, with_defaults
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.gate.policy import PENDING_RULE, check_policy
from control_plane.agent.adaptive.gate.rules import DEFAULT_RULES, StaticRules
from control_plane.agent.adaptive.gate.static import check_source
from control_plane.agent.adaptive.invoker import Invoker
from control_plane.agent.adaptive.ports import Approver, Gate

#: ``(version) -> violations``: the checks of an external tool's declaration
#: (hosts, credential, operations) that need the deployment's trust config.
IoCheck = Callable[[ToolVersion], list[Violation]]


def check_io_declaration(version: ToolVersion) -> list[Violation]:
    """The external-access declaration agrees with the capabilities, so what an
    approver reads (capabilities, hosts, credential name) is the whole truth."""
    io, caps = version.io, version.capability_set
    found: list[Violation] = []
    if not io.empty and Capability.IO_MEDIATED not in caps:
        found.append(
            Violation(
                "io_capability",
                "the tool declares io but not the capability 'io.mediated'",
                "add 'io.mediated' to capabilities (it needs a person's approval)",
            )
        )
    if Capability.IO_MEDIATED in caps and (not io.hosts or not io.operations):
        found.append(
            Violation(
                "io_incomplete",
                "'io.mediated' needs io.hosts and at least one io.operations entry",
                'io: {"hosts": ["api.example.com"], "operations": '
                '[{"name": "get_item", "method": "GET", "path": "/items/{id}"}]}',
            )
        )
    if io.credential and Capability.SECRETS_READ not in caps:
        found.append(
            Violation(
                "io_credential_capability",
                "a named credential needs the capability 'secrets.read'",
                "add 'secrets.read'; the credential is injected by the host, "
                "you only name it",
            )
        )
    if io.writes and Capability.WRITE_EXTERNAL not in caps:
        found.append(
            Violation(
                "io_write_capability",
                "an operation writes (non-GET) but the capability "
                "'write.external' is not declared",
                "add 'write.external' (it needs two approvers)",
            )
        )
    return found


def check_contract(version: ToolVersion, rules: StaticRules) -> list[Violation]:
    """The declared tests: present, bounded, unique and consistent with the
    schema and the declared needs."""
    found: list[Violation] = check_io_declaration(version)
    tests = version.tests
    if not tests:
        return [
            *found,
            Violation(
                "no_tests",
                "a tool needs at least one declared test",
                'add tests: [{"name": "...", "args": {...}, "expect": {"contains": "..."}}]',
            ),
        ]
    if len(tests) > rules.max_tests:
        found.append(Violation("too_many_tests", f"at most {rules.max_tests} tests"))
    names = [t.name for t in tests]
    if len(set(names)) != len(names):
        found.append(Violation("duplicate_test", "test names must be unique"))
    schema = version.args_schema
    for test in tests:
        problems = validate_instance(schema, with_defaults(schema, test.args))
        if problems:
            found.append(
                Violation(
                    "test_args",
                    f"test {test.name!r}: " + "; ".join(problems),
                    "its args must satisfy args_schema",
                )
            )
        stray = sorted(set(test.ctx) - set(version.needs))
        if stray:
            found.append(
                Violation(
                    "test_ctx",
                    f"test {test.name!r} sets ctx {stray} which the tool does not declare in needs",
                )
            )
    return found


class DefaultGate(Gate):
    def __init__(
        self,
        *,
        scope: Scope,
        invoker: Invoker,
        approver: Approver,
        engine: PolicyEngine = PolicyEngine(),
        rules: StaticRules = DEFAULT_RULES,
        io_check: Optional[IoCheck] = None,
    ) -> None:
        self.io_check = io_check
        self.scope = scope
        self.invoker = invoker
        self.approver = approver
        self.engine = engine
        self.rules = rules

    async def evaluate(self, version: ToolVersion) -> GateReport:
        contract = check_contract(version, self.rules)
        if self.io_check is not None:
            contract += self.io_check(version)
        stages = (
            ("contract", contract),
            ("static", check_source(version.code, self.rules)),
            (
                "policy",
                await check_policy(version, self.scope, self.engine, self.approver),
            ),
        )
        # An approval that is merely pending is not a refusal: the tests still
        # run (against fixtures, never a network) so the approver is shown a
        # version that works, and the version waits in ``pending_approval``.
        waiting = tuple(
            v for _, found in stages for v in found if v.rule == PENDING_RULE
        )
        violations = tuple(
            v for _, found in stages for v in found if v.rule != PENDING_RULE
        )
        if violations:
            stage = next(
                name
                for name, found in stages
                if any(v.rule != PENDING_RULE for v in found)
            )
            return GateReport(False, stage, violations)
        # the declared tests are independent (each its own sandbox run, nothing
        # committed), so they run together: the gate costs the slowest test, not
        # the sum. ``gather`` keeps the declared order in the report.
        results = list(
            await asyncio.gather(*(self._run_test(version, t) for t in version.tests))
        )
        passed = all(r.passed for r in results)
        if passed and waiting:
            return GateReport(False, "approval", waiting, tuple(results))
        return GateReport(passed, "passed" if passed else "tests", (), tuple(results))

    async def _run_test(self, version: ToolVersion, test) -> TestResult:
        try:
            result, _ = await self.invoker.call(version, test.args, test.ctx)
        except Exception as error:  # infrastructure: fail closed, say so
            return TestResult(
                test.name, False, f"could not run: {type(error).__name__}"
            )
        if not result.ok:
            error = result.error
            where = f" (line {error.line})" if error.line else ""
            return TestResult(test.name, False, f"{error.kind}: {error.message}{where}")
        misses = check_expectation(test.expect, result.context, result.extra_kwargs)
        if misses:
            return TestResult(test.name, False, "; ".join(misses))
        return TestResult(test.name, True)


__all__ = ["DefaultGate", "IoCheck", "check_contract", "check_io_declaration"]
