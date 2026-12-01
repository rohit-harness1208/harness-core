"""Test seams of learning: a scripted judge model, fixed banks, fake runners.

Like ``adaptive.testing`` these are for tests and local tries, never wired in
production. A script is data (a reply or a function of the request text per
purpose), so every learner and gate path runs with no network.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence, Union

from control_plane.agent.adaptive.learning.ports import (
    BankMaker,
    BankTask,
    Embedder,
    LearnerModel,
    ModelReply,
    TaskResult,
)

Reply = Union[Mapping[str, Any], Callable[[str], Mapping[str, Any]]]


class ScriptedLearner(LearnerModel):
    """Answers by ``purpose`` from a script. A value may be a dict, a
    function of the user text, or a list consumed one per call (the last one
    repeats). Every call is kept in ``calls`` for assertions."""

    def __init__(
        self,
        script: Mapping[str, Union[Reply, Sequence[Reply]]],
        *,
        tokens: int = 100,
    ) -> None:
        self.script = dict(script)
        self.tokens = tokens
        self.calls: list[dict[str, Any]] = []
        self._cursor: dict[str, int] = {}

    async def json(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        schema: Mapping[str, Any],
        max_output_tokens: int = 3000,
    ) -> ModelReply:
        self.calls.append({"purpose": purpose, "system": system, "user": user})
        if purpose not in self.script:
            raise AssertionError(f"no scripted reply for purpose {purpose!r}")
        entry = self.script[purpose]
        if isinstance(entry, (list, tuple)):
            index = min(self._cursor.get(purpose, 0), len(entry) - 1)
            self._cursor[purpose] = index + 1
            entry = entry[index]
        data = entry(user) if callable(entry) else entry
        return ModelReply(data, self.tokens, self.tokens // 2)

    def count(self, purpose: str) -> int:
        return sum(1 for c in self.calls if c["purpose"] == purpose)


class FixedBank(BankMaker):
    def __init__(
        self,
        tasks: Sequence[BankTask],
        neighbours: Sequence[BankTask] = (),
    ) -> None:
        self._tasks, self._neigh = list(tasks), list(neighbours)
        self.excluded: list[Sequence[str]] = []

    async def tasks_for(self, skill, n, exclude_runs=()):
        self.excluded.append(tuple(exclude_runs))
        return self._tasks[:n]

    async def neighbour_tasks(self, skill, n):
        return self._neigh[:n]


def fake_runner(
    with_skill: Callable[[BankTask, int], TaskResult],
    without: Callable[[BankTask, int], TaskResult],
):
    """A ``SkillRunner`` whose result depends on whether the candidate (the
    last library entry whose name is ``candidate``) is present."""

    async def run(task: BankTask, library: Sequence[Any], epoch: int) -> TaskResult:
        has = any("candidate" in getattr(v, "name", "") for v in library)
        return with_skill(task, epoch) if has else without(task, epoch)

    return run


class HashEmbedder(Embedder):
    """A deterministic toy embedder (bag of hashed tokens) for retrieval tests."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import hashlib

        from control_plane.agent.adaptive.learning.domain.retrieval import tokenize

        self.calls += 1
        out = []
        for text in texts:
            vector = [0.0] * self.dims
            for token in tokenize(text):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vector[h % self.dims] += 1.0
            out.append(vector)
        return out


__all__ = [
    "FixedBank",
    "HashEmbedder",
    "ScriptedLearner",
    "fake_runner",
]
