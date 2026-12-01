"""The ``Sandbox`` socket: somewhere to run model-written Python.

A plug runs code in isolation and answers ``(exit code, output)``: the output
on success, the error text otherwise, never raising for a failed run. The
agent kernel picks the deployment's plug from ``clients/<x>/config.yaml``
(``sandbox``, default ``executor``: our sandbox executor service).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Optional


class Sandbox(ABC):
    """Runs Python code in isolation."""

    name: ClassVar[str]

    @abstractmethod
    async def run(
        self,
        code: str,
        *,
        workdir: Optional[str] = None,
        timeout: float = 15.0,
        data_tar_base64: Optional[str] = None,
    ) -> tuple[int, str]:
        """Run ``code`` with the data in ``data_tar_base64`` (a base64 gzipped
        tar) or read from ``workdir``; ``(exit code, output or error)``."""
        ...


__all__ = ["Sandbox"]
