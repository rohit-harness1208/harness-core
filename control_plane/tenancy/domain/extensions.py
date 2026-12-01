"""A registry of the client's extensions, keyed by extension-point type.

An extension point is a class (usually abstract) that core code calls; the
client pack registers a zero-argument factory that builds its implementation.
``get`` builds a fresh object on every call and checks it is an instance of
the point, as the old provider lookups did. One client runs per process, so
there is no tenant argument.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, overload

T = TypeVar("T")

_MISSING: Any = object()


class MissingExtension(LookupError):
    """No factory is registered for this extension point."""


class DuplicateExtension(ValueError):
    """A factory is already registered for this extension point."""


class ExtensionRegistry:
    """Where a pack's ``extensions.register`` plugs in its implementations.

    ``register(point, factory)`` once per point (a second raises
    ``DuplicateExtension``); core later calls ``get(point)`` to build one.
    """

    def __init__(self) -> None:
        self._factories: dict[type, Callable[[], object]] = {}

    def register(self, point: type[T], factory: Callable[[], T]) -> None:
        """Use ``factory`` to build ``point``; each point is registered once."""
        if point in self._factories:
            raise DuplicateExtension(
                f"An extension for {point.__qualname__} is already registered"
            )
        self._factories[point] = factory

    @overload
    def get(self, point: type[T]) -> T: ...

    @overload
    def get(self, point: type[T], default: T | None) -> T | None: ...

    def get(self, point: type[T], default: Any = _MISSING) -> Any:
        """A new ``point`` from its factory, or ``default`` when none is registered.

        Without a default, a missing extension raises ``MissingExtension``. A
        factory that returns something other than a ``point`` raises
        ``TypeError``.
        """
        factory = self._factories.get(point)
        if factory is None:
            if default is not _MISSING:
                return default
            raise MissingExtension(
                f"No extension is registered for {point.__qualname__}"
            )
        extension = factory()
        if not isinstance(extension, point):
            raise TypeError(
                f"The factory for {point.__qualname__} returned "
                f"{type(extension).__qualname__}, not a {point.__qualname__}"
            )
        return extension

    def points(self) -> dict[type, Callable[[], object]]:
        """Every registered point with its factory (for tooling such as the pack check)."""
        return dict(self._factories)

    def __contains__(self, point: type) -> bool:
        return point in self._factories
