"""``UiPipeline``: one request in, one checked artifact (or reasons) out.

There is one door: a tool whose output carries ``extra_kwargs.ui_artifact``
(the OUTPUT CONTRACT; showing UI is not a built-in operation). The request is
``{artifact_id?, kind, source}`` (new or full replacement), ``{artifact_id,
patches}`` (``patch`` is accepted as an alias), ``{mutates: id, ...}`` (replace
another live card) or ``{close: id}``. Order, cheapest first, nothing committed until everything passed:

1. resolve the request against the conversation's ``ArtifactBook`` (new card,
   in-place update by id, replace another card via ``mutates``, minimal patches);
2. static check by kind (``html``: the card policy; ``react``: ``check_react``);
3. the render quality gate (headless render, report, optional vision screener);
4. commit to the book, which gives the artifact its version.

A refusal returns every violation with its fix so the agent repairs and retries;
the book is unchanged.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.domain.report import Violation
from control_plane.agent.adaptive.domain.ui_artifact import (
    KINDS,
    ArtifactBook,
    ArtifactError,
    UiArtifact,
)
from control_plane.agent.adaptive.outputs import check_html
from control_plane.agent.adaptive.ui import modes as ui_modes
from control_plane.agent.adaptive.ui.declarative import (
    DeclarativeStage,
    wants_declarative,
)
from control_plane.agent.adaptive.ui.mcp_app_stage import McpAppStage, wants_mcp_app
from control_plane.agent.adaptive.ui.mcp_apps_check import McpAppPolicy
from control_plane.agent.adaptive.ui.quality import QualityGate
from control_plane.agent.adaptive.ui.react_check import (
    DESIGN_MODULE,
    ReactPolicy,
    check_react,
)
from control_plane.agent.adaptive.ui.results import (
    DataRefError,
    ResultBook,
    literal,
    strip_literal,
)

_VAR = re.compile(r"var\(\s*--([\w-]+)")
#: request fields the pipeline understands
FIELDS = frozenset(
    {"artifact_id", "kind", "source", "patches", "patch", "mutates", "close", "data"}
)


@dataclasses.dataclass(frozen=True)
class UiOutcome:
    ok: bool
    artifact: Optional[UiArtifact] = None
    violations: tuple[Violation, ...] = ()
    warnings: tuple[str, ...] = ()
    #: id of a card the request closed (``{close: id}``); ``artifact`` is None
    closed: Optional[str] = None

    def message(self) -> str:
        return "; ".join(
            f"[{v.rule}] {v.message}" + (f" -> {v.hint}" if v.hint else "")
            for v in self.violations
        )


class UiPipeline:
    def __init__(
        self,
        *,
        design: Optional[DesignSystem] = None,
        book: Optional[ArtifactBook] = None,
        quality: Optional[QualityGate] = None,
        module: str = DESIGN_MODULE,
        modes: Optional[Sequence[str]] = None,
        tools: Optional[Any] = None,
        mcp_policy: Optional[McpAppPolicy] = None,
        results: Optional[ResultBook] = None,
    ) -> None:
        #: the conversation's data-tool results a card may bind (None: data by reference is off)
        self.results = results
        #: modes the client allows (None: no restriction); see ``ui/modes.py``
        self.modes = tuple(modes) if modes is not None else None
        self.declarative = DeclarativeStage(design, book or ArtifactBook(), tools)
        self.mcp_apps = McpAppStage(self.declarative.book, mcp_policy, tools)
        self.design = design
        self.book = self.declarative.book
        self.quality = quality
        self.module = module

    def react_policy(self) -> ReactPolicy:
        design = self.design
        if design is None:
            return ReactPolicy(module=self.module)
        return ReactPolicy(
            frozenset(design.components), design.token_names, self.module
        )

    async def process(
        self,
        raw: Mapping[str, Any],
        *,
        default_id: Optional[str] = None,
        commit: bool = True,
        kinds: Sequence[str] = KINDS,
    ) -> UiOutcome:
        if not isinstance(raw, Mapping):
            return _refuse(
                Violation("artifact_request", "ui_artifact must be an object")
            )
        unknown = sorted(set(raw) - FIELDS)
        if unknown:
            return _refuse(
                Violation(
                    "artifact_request",
                    f"unknown fields {unknown}",
                    f"allowed: {sorted(FIELDS)}",
                )
            )
        if "close" in raw:
            return self._close(raw, commit)
        if wants_declarative(raw, self.book, default_id):
            return self._declarative(raw, default_id, commit, kinds)
        if wants_mcp_app(raw, self.book, default_id):
            return self._mcp_app(raw, default_id, commit, kinds)
        if "patch" in raw:
            patch = raw["patch"]
            raw = {k: v for k, v in raw.items() if k != "patch"}
            raw["patches"] = [patch] if isinstance(patch, Mapping) else patch
        bound: Optional[dict] = None
        if "data" in raw:
            raw = dict(raw)
            refs = raw.pop("data")
            if refs is not None:
                if self.results is None:
                    return _refuse(
                        Violation(
                            "data_ref",
                            "data by reference is not available in this session",
                            "put the data in the source",
                        )
                    )
                try:
                    bound = self.results.resolve(refs)
                except DataRefError as error:
                    return _refuse(Violation("data_ref", error.message, error.hint))
        try:
            draft = self.book.resolve(raw, default_id)
        except ArtifactError as error:
            return _refuse(Violation("artifact_request", error.message, error.hint))
        if self.modes is not None and draft.kind not in self.modes:
            return _refuse(
                Violation(
                    "ui_mode",
                    ui_modes.refusal(draft.kind, self.modes, self.design),
                    "use an allowed mode or answer in text",
                )
            )
        if draft.kind not in kinds:
            return _refuse(
                Violation(
                    "artifact_kind",
                    f"this tool may not produce {draft.kind!r} artifacts",
                    f"declare capability 'ui.{draft.kind}' (allowed here: {list(kinds)})",
                )
            )
        body, had_data = strip_literal(draft.source)
        if draft.kind == "react" and (bound is not None or had_data):
            found, tokens = self._static(
                draft.kind, body
            )  # the model's own code is what is judged
            if not found and not re.search(r"\bDATA\b", body):
                found = [
                    Violation(
                        "data_ref",
                        "data was bound but the source never reads DATA",
                        "read the bound values as DATA.<name> in the component",
                    )
                ]
            if found:
                return _refuse(*found)
            if bound is not None:
                draft = dataclasses.replace(draft, source=body + literal(bound))
        else:
            if bound is not None:
                return _refuse(
                    Violation(
                        "data_ref",
                        "data by reference is for react cards",
                        "kind: react, or put the data in the source",
                    )
                )
            if re.search(r"\bDATA\b", body) and draft.kind == "react":
                return _refuse(
                    Violation(
                        "data_ref",
                        "the source reads DATA but no data was bound",
                        "pass data: {name: result handle}",
                    )
                )
            found, tokens = self._static(draft.kind, draft.source)
            if found:
                return _refuse(*found)
        warnings: tuple[str, ...] = ()
        if self.quality is not None:
            tokens_map = dict(self.design.tokens) if self.design else {}
            quality = await self.quality.check(draft.kind, draft.source, tokens_map)
            warnings = quality.warnings
            if not quality.ok:
                return _refuse(*quality.violations, warnings=warnings)
        if commit:
            artifact = self.book.commit(draft, tokens)
        else:
            artifact = UiArtifact(
                draft.artifact_id,
                draft.kind,
                draft.source,
                draft.version,
                tuple(sorted(set(tokens))),
                draft.mutates,
            )
        return UiOutcome(True, artifact, (), warnings)

    def _declarative(
        self,
        raw: Mapping[str, Any],
        default_id: Optional[str],
        commit: bool,
        kinds: Sequence[str],
    ) -> UiOutcome:
        if self.modes is not None and "declarative" not in self.modes:
            return _refuse(
                Violation(
                    "ui_mode",
                    ui_modes.refusal("declarative", self.modes, self.design),
                    "use an allowed mode or answer in text",
                )
            )
        if "declarative" not in kinds:
            return _refuse(
                Violation(
                    "artifact_kind",
                    "this tool may not produce 'declarative' artifacts",
                    f"declare capability 'ui.declarative' (allowed here: {list(kinds)})",
                )
            )
        draft, _surface, found = self.declarative.check(raw, default_id)
        if found or draft is None:
            return _refuse(*found)
        if commit:
            artifact = self.book.commit(draft, ())
        else:
            artifact = UiArtifact(
                draft.artifact_id,
                draft.kind,
                draft.source,
                draft.version,
                (),
                draft.mutates,
            )
        return UiOutcome(True, artifact)

    def _close(self, raw: Mapping[str, Any], commit: bool) -> UiOutcome:
        target = raw["close"]
        if (
            len(raw) != 1
            or not isinstance(target, str)
            or self.book.get(target) is None
        ):
            live = [a.artifact_id for a in self.book.live] or "none"
            return _refuse(
                Violation(
                    "artifact_request",
                    f"close needs {{close: <id of a live card>}} alone, got {dict(raw)!r}",
                    f"live cards: {live}",
                )
            )
        if commit:
            self.book.close(target)
        return UiOutcome(True, None, (), (), closed=target)

    def _mcp_app(
        self,
        raw: Mapping[str, Any],
        default_id: Optional[str],
        commit: bool,
        kinds: Sequence[str],
    ) -> UiOutcome:
        if self.modes is not None and "mcp_app" not in self.modes:
            return _refuse(
                Violation(
                    "ui_mode",
                    ui_modes.refusal("mcp_app", self.modes, self.design),
                    "use an allowed mode or answer in text",
                )
            )
        if "mcp_app" not in kinds:
            return _refuse(
                Violation(
                    "artifact_kind",
                    "this tool may not produce 'mcp_app' artifacts",
                    f"declare capability 'ui.mcp_app' (allowed here: {list(kinds)})",
                )
            )
        draft, found = self.mcp_apps.check(raw, default_id)
        if found or draft is None:
            return _refuse(*found)
        if commit:
            artifact = self.book.commit(draft, ())
        else:
            artifact = UiArtifact(
                draft.artifact_id,
                draft.kind,
                draft.source,
                draft.version,
                (),
                draft.mutates,
            )
        return UiOutcome(True, artifact)

    def _static(self, kind: str, source: str) -> tuple[list[Violation], Sequence[str]]:
        if kind == "react":
            report = check_react(source, self.react_policy())
            return list(report.violations), report.tokens_used
        found = check_html(source, self.design)
        return found, sorted(set(_VAR.findall(source)))


def _refuse(*violations: Violation, warnings: tuple[str, ...] = ()) -> UiOutcome:
    return UiOutcome(False, None, tuple(violations), warnings)


__all__ = ["FIELDS", "UiOutcome", "UiPipeline"]
