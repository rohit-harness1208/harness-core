"""Errors the agent harness raises."""

from __future__ import annotations


class UnknownPlugin(LookupError):
    """A plugin name the kernel's registry does not know, or a missing one.

    Raised when the deployment's plugins are resolved (at startup and on the
    first run), so a typo in ``clients/<x>/config.yaml`` fails loudly instead of
    falling back to a default.
    """

    def __init__(self, kind: str, name: object, known: list[str]) -> None:
        self.kind = kind
        self.name = name
        self.known = known
        if not name:
            message = f"no {kind} plugin named (known: {', '.join(known)})"
        else:
            message = f"unknown {kind} plugin {name!r} (known: {', '.join(known)})"
        super().__init__(message)


class UnknownToolNeed(ValueError):
    """A tool declared a need the injector cannot fill."""

    def __init__(self, tool: str, need: object) -> None:
        self.tool = tool
        self.need = need
        super().__init__(f"tool {tool!r} declares an unknown need {need!r}")


class ModelBuildFailed(Exception):
    """The agent's model could not be built (e.g. no OpenAI or Azure key).

    The old agent built its model in ``__init__``, so this failure surfaced
    before the run started: the run's caller published only its workflow error
    event. The model is now built on the first model call (after the prompt it
    is traced with), so the orchestration re-raises the original error without
    publishing its own error event, to keep the old event sequence.
    """

    def __init__(self, original: Exception) -> None:
        super().__init__(str(original))
        self.original = original


__all__ = ["ModelBuildFailed", "UnknownPlugin", "UnknownToolNeed"]
