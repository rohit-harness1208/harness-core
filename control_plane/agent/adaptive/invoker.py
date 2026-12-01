"""One checked call of a tool version: args in, run, result out.

Both the gate's declared tests and a live call go through here, so they obey
the same rules: arguments are validated against the schema (with defaults)
before anything runs, only the declared needs reach ``ctx``, the output keys
and html card obey the output policy, secrets are scrubbed, and an oversize
result is kept whole as an artifact with a head/tail preview left in context.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.capability import Capability
from control_plane.agent.adaptive.domain.report import (
    ExecError,
    ExecutionResult,
    Limits,
)
from control_plane.agent.adaptive.domain.schema import validate_instance, with_defaults
from control_plane.agent.adaptive.domain.shaping import shape
from control_plane.agent.adaptive.domain.tool import ToolVersion
from control_plane.agent.adaptive.outputs import check_output
from control_plane.agent.adaptive.ports import ArtifactStore, Scrubber, ToolExecutor
from control_plane.agent.adaptive.ui.pipeline import UiPipeline


def preview(text: str, limit: int) -> str:
    """Head and tail of ``text`` within about ``limit`` chars."""
    head, tail = int(limit * 0.7), int(limit * 0.3)
    return f"{text[:head]}\n...[{len(text) - head - tail} chars omitted]...\n{text[-tail:]}"


class Invoker:
    def __init__(
        self,
        executor: ToolExecutor,
        *,
        design: Optional[DesignSystem] = None,
        limits: Limits = Limits(),
        scrubber: Optional[Scrubber] = None,
        artifacts: Optional[ArtifactStore] = None,
        ui: Optional[UiPipeline] = None,
        read_hint: str = "",
    ) -> None:
        #: how the model reads a stored oversize result back (empty: no hint)
        self.read_hint = read_hint
        self.executor = executor
        self.design = design
        self.limits = limits
        self.scrubber = scrubber
        self.artifacts = artifacts
        self.ui = ui

    async def call(
        self,
        version: ToolVersion,
        args: Mapping[str, Any],
        ctx: Optional[Mapping[str, Any]] = None,
        *,
        live: bool = False,
        fields: Optional[Sequence[str]] = None,
    ) -> tuple[ExecutionResult, str]:
        """``(result, artifact)``: ``artifact`` names the stored full output
        when the context was cut, else ``""``."""
        schema = version.args_schema
        args = with_defaults(schema, args)
        problems = validate_instance(schema, args)
        if problems:
            return (
                ExecutionResult.failure(
                    ExecError(
                        "invalid_args",
                        "; ".join(problems),
                        hint=f"arguments schema: {version.args_schema_json}",
                    )
                ),
                "",
            )
        given = ctx or {}
        declared = {need: given.get(need) for need in version.needs}
        result = await self.executor.execute(version, args, declared, self.limits)
        if not result.ok:
            return result, ""
        violations = check_output(version, result.extra_kwargs, self.design)
        if violations:
            text = "; ".join(
                f"{v.message} ({v.hint})" if v.hint else v.message for v in violations
            )
            return (
                ExecutionResult.failure(
                    ExecError(
                        "policy", text, hint="fix the output with tool(op='update')"
                    ),
                    result.duration_ms,
                ),
                "",
            )
        extra = dict(result.extra_kwargs)
        if live and self.ui is not None:
            self._remember(version, result.context)
        if "ui_artifact" in extra:
            failure = await self._ui_artifact(version, extra, live)
            if failure is not None:
                return ExecutionResult.failure(failure, result.duration_ms), ""
        context = result.context
        if self.scrubber is not None:
            context = self.scrubber.scrub(context)
            if isinstance(extra.get("html_card"), str):
                extra["html_card"] = self.scrubber.scrub(extra["html_card"])
            shown = extra.get("ui_artifact")
            if isinstance(shown, dict) and isinstance(shown.get("source"), str):
                shown["source"] = self.scrubber.scrub(shown["source"])
        if fields:  # the model asked for these fields only: trim before any size cap
            shaped = shape(context, fields)
            context = shaped.text
            if shaped.note:
                context += f"\n[{shaped.note}]"
        if live and self.ui is not None and "ui_artifact" in extra:
            context = (context + "\n" if context else "") + self._shown_note(extra)
        artifact, truncated = "", False
        if len(context) > self.limits.max_context_chars:
            truncated = True
            if self.artifacts is not None:
                artifact = str(await self.artifacts.put(context))
            context = preview(context, self.limits.max_context_chars)
            if artifact:
                context += f"\n[full output kept as {artifact}{self.read_hint}]"
        return (
            ExecutionResult(
                ok=True,
                context=context,
                extra_kwargs=extra,
                duration_ms=result.duration_ms,
                truncated=truncated,
                stdout=result.stdout,
            ),
            artifact,
        )

    def _remember(self, version: ToolVersion, context: str) -> None:
        """Keep the latest JSON result of a created tool so a declarative
        surface can bind to it (``bind_result``). Not JSON: nothing is kept."""
        try:
            parsed = json.loads(context)
        except (TypeError, ValueError):
            return
        if isinstance(parsed, (dict, list)):
            self.ui.book.tool_results[version.name] = parsed

    def _shown_note(self, extra: Mapping[str, Any]) -> str:
        """One line for the model: what the user sees now and which cards are
        live (so it evolves them by id instead of piling up new ones)."""
        shown = extra["ui_artifact"]
        live = ", ".join(f"{a.artifact_id} v{a.version}" for a in self.ui.book.live)
        if shown.get("closed"):
            head = f"[card {shown['closed']} closed"
        else:
            head = f"[card {shown.get('artifact_id')} v{shown.get('version')} shown"
        return f"{head}; live cards: {live or 'none'}]"

    async def _ui_artifact(
        self, version: ToolVersion, extra: dict[str, Any], live: bool
    ) -> Optional[ExecError]:
        """Run the UI pipeline on ``extra["ui_artifact"]`` and replace it with
        the checked artifact (id, version, tokens). A declared test (``live``
        False) is judged in full but commits nothing to the conversation."""
        if self.ui is None:
            return ExecError(
                "policy",
                "ui_artifact is not available in this session",
                hint="return an html_card instead",
            )
        kinds = tuple(
            kind
            for kind in ("html", "react", "declarative", "mcp_app")
            if Capability(f"ui.{kind}") in version.capability_set
        )
        outcome = await self.ui.process(
            extra["ui_artifact"],
            default_id=artifact_id_for(version.name),
            commit=live,
            kinds=kinds,
        )
        if not outcome.ok or (outcome.artifact is None and outcome.closed is None):
            return ExecError(
                "ui_gate",
                outcome.message(),
                hint="nothing was shown and the live card is unchanged; fix the "
                "tool with tool(op='update', ...): every item above is a rule. "
                "Evolve a live card with {artifact_id, patches} instead of a new card",
            )
        if outcome.artifact is None:
            extra["ui_artifact"] = {"closed": outcome.closed}
        else:
            extra["ui_artifact"] = outcome.artifact.to_event()
        return None


def artifact_id_for(tool_name: str) -> str:
    """The default artifact id of a tool: its name, as a valid artifact id."""
    cleaned = "".join(c if c.isalnum() else "_" for c in tool_name.lower())
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "a" + cleaned
    return cleaned[:40]


__all__ = ["Invoker", "artifact_id_for", "preview"]
