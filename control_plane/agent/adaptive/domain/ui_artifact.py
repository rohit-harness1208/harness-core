"""UI artifacts: the cards a conversation shows, and how one evolves in place.

An artifact is SOURCE (``html`` markup or ``react`` TSX/JSX) plus what the
harness learned about it: a version, the design tokens it uses and which
artifact it evolves. The product idea is that a conversation holds at most one
or two live artifacts and the agent *mutates* them (a minimal patch, not a new
card) as the conversation moves: ``ArtifactBook`` enforces that, so a model that
would pile up cards is told to evolve one instead.

Pure stdlib; nothing here renders or validates source (that is ``ui/``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Any, Mapping, Optional, Sequence

from control_plane.agent.adaptive.domain.errors import InvalidRequest

KINDS = ("html", "react", "declarative", "mcp_app")
MAX_LIVE = 2
MAX_PATCHES = 12
ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


class ArtifactError(InvalidRequest):
    """The request about an artifact is malformed or violates the book rules."""

    code = "artifact_error"


@dataclasses.dataclass(frozen=True)
class UiArtifact:
    artifact_id: str
    kind: str
    source: str
    version: int
    tokens_used: tuple[str, ...] = ()
    #: id of the artifact this version evolves (its own id for an in-place
    #: update, another id when it replaces one); None for a first version
    mutates: Optional[str] = None

    @property
    def hash(self) -> str:
        body = f"{self.artifact_id}\x00{self.kind}\x00{self.source}"
        return hashlib.sha256(body.encode()).hexdigest()

    def to_event(self) -> dict[str, Any]:
        """The ``ui_artifact`` event body (ADAPTIVE-CONTRACT-v0): ``mutates`` is
        the evolved artifact's id (truthy, so a boolean reader still works)."""
        body: dict[str, Any] = {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "source": self.source,
            "tokens_used": list(self.tokens_used),
            "version": self.version,
        }
        if self.mutates:
            body["mutates"] = self.mutates
        return body


@dataclasses.dataclass(frozen=True)
class Draft:
    """A resolved request: what the next artifact version would be, before it
    has passed any check. Committing it to the book is a separate step so a
    refused draft changes nothing."""

    artifact_id: str
    kind: str
    source: str
    version: int
    mutates: Optional[str]
    #: id retired by this draft when it evolves a different artifact
    retires: Optional[str] = None


def apply_patches(source: str, patches: Any) -> str:
    """Apply ``[{"find": str, "replace": str}]`` in order. Each ``find`` must
    occur exactly once (else the model is told how to disambiguate), so a patch
    can never silently edit the wrong place."""
    if not isinstance(patches, Sequence) or isinstance(patches, (str, bytes)):
        raise ArtifactError(
            "patches must be a list of {find, replace}",
            hint='e.g. patches: [{"find": "Total", "replace": "Total (kg)"}]',
        )
    if not patches or len(patches) > MAX_PATCHES:
        raise ArtifactError(
            f"give between 1 and {MAX_PATCHES} patches",
            hint="for a bigger change send the full source instead",
        )
    for number, patch in enumerate(patches, 1):
        if (
            not isinstance(patch, Mapping)
            or not isinstance(patch.get("find"), str)
            or not isinstance(patch.get("replace"), str)
            or not patch["find"]
        ):
            raise ArtifactError(
                f"patch {number} must be {{find: non-empty text, replace: text}}"
            )
        count = source.count(patch["find"])
        if count != 1:
            raise ArtifactError(
                f"patch {number}: 'find' text occurs {count} times (it must occur exactly once)",
                hint="include more surrounding text so it is unique"
                if count
                else "copy the text exactly from the source you last sent for this card",
                details={"patch": number},
            )
        source = source.replace(patch["find"], patch["replace"], 1)
    return source


class ArtifactBook:
    """The live artifacts of one conversation (and every version's history)."""

    def __init__(self, max_live: int = MAX_LIVE) -> None:
        self.max_live = max_live
        self._live: dict[str, UiArtifact] = {}
        self._history: dict[str, list[UiArtifact]] = {}
        #: what a card shows, in plain words for the assistant (written by whoever built it), by id
        self.notes: dict[str, str] = {}
        #: latest result (parsed JSON) of each created tool, for declarative
        #: ``bind_result`` (recorded by the invoker on a live call)
        self.tool_results: dict[str, Any] = {}

    # ---------- reads ----------

    @property
    def live(self) -> tuple[UiArtifact, ...]:
        return tuple(self._live.values())

    def get(self, artifact_id: str) -> Optional[UiArtifact]:
        return self._live.get(artifact_id)

    def history(self, artifact_id: str) -> tuple[UiArtifact, ...]:
        return tuple(self._history.get(artifact_id, ()))

    # ---------- resolve (pure) ----------

    def resolve(
        self, raw: Mapping[str, Any], default_id: Optional[str] = None
    ) -> Draft:
        """Turn a request into a ``Draft`` or raise ``ArtifactError``.

        Fields: ``artifact_id`` (defaults to ``default_id``), ``kind`` (needed
        with full ``source``), ``source`` or ``patches`` (a minimal edit of the
        base), ``mutates`` (the id of another live artifact this one replaces).
        """
        artifact_id = raw.get("artifact_id", default_id)
        if not isinstance(artifact_id, str) or not ID_PATTERN.match(artifact_id):
            raise ArtifactError(
                f"artifact_id {artifact_id!r} is not valid",
                hint="lowercase letters, digits and underscores, starting with a letter",
            )
        mutates = raw.get("mutates")
        if mutates is not None and (
            not isinstance(mutates, str) or mutates not in self._live
        ):
            raise ArtifactError(
                f"mutates {mutates!r} is not a live artifact",
                hint=f"live artifacts: {sorted(self._live) or 'none'}",
            )
        if mutates == artifact_id:
            mutates = None
        own = self._live.get(artifact_id)
        base = own or (self._live[mutates] if mutates else None)
        has_source, has_patches = "source" in raw, "patches" in raw
        if has_source == has_patches:
            raise ArtifactError(
                "send exactly one of 'source' (full) or 'patches' (minimal edit)",
                hint="patches need an existing artifact to edit",
            )
        if has_patches:
            if base is None:
                raise ArtifactError(
                    "patches need an existing artifact (none to edit)",
                    hint=f"live artifacts: {sorted(self._live) or 'none'}; "
                    "send the full 'source' and 'kind' to create one",
                )
            source = apply_patches(base.source, raw["patches"])
            kind = base.kind
        else:
            source = raw["source"]
            kind = raw.get("kind", base.kind if base else None)
            if not isinstance(source, str) or not source.strip():
                raise ArtifactError("source must be a non-empty string")
        if kind not in KINDS:
            raise ArtifactError(
                f"kind must be one of {list(KINDS)}",
                hint="'declarative' for a catalog surface, 'react' for TSX with "
                "design-system components, 'html' for plain markup",
            )
        if own is not None:
            evolved: Optional[str] = artifact_id
            version, retires = own.version + 1, None
        elif mutates is not None:
            assert base is not None
            evolved, version, retires = mutates, base.version + 1, mutates
        else:
            evolved, version, retires = None, 1, None
            if len(self._live) >= self.max_live:
                raise ArtifactError(
                    f"this conversation already shows {len(self._live)} cards "
                    f"({sorted(self._live)}); at most {self.max_live}",
                    hint="evolve one: send its artifact_id with patches (or "
                    "mutates=<id> with a new source), or close one first",
                    details={"live": sorted(self._live)},
                )
        return Draft(artifact_id, kind, source, version, evolved, retires)

    # ---------- commit ----------

    def commit(self, draft: Draft, tokens_used: Sequence[str] = ()) -> UiArtifact:
        """Record a draft that passed every check; returns the artifact."""
        artifact = UiArtifact(
            draft.artifact_id,
            draft.kind,
            draft.source,
            draft.version,
            tuple(sorted(set(tokens_used))),
            draft.mutates,
        )
        if draft.retires is not None:
            self._live.pop(draft.retires, None)
        self._live[artifact.artifact_id] = artifact
        self._history.setdefault(artifact.artifact_id, []).append(artifact)
        return artifact

    def close(self, artifact_id: str) -> None:
        if self._live.pop(artifact_id, None) is None:
            raise ArtifactError(
                f"no live artifact {artifact_id!r}",
                hint=f"live artifacts: {sorted(self._live) or 'none'}",
            )


__all__ = [
    "ArtifactBook",
    "ArtifactError",
    "Draft",
    "ID_PATTERN",
    "KINDS",
    "MAX_LIVE",
    "UiArtifact",
    "apply_patches",
]
