"""Canary leak scan: prove a secret value appears nowhere it must not.

Plant a canary (an unmistakable credential value) in the broker only, run the
system, then scan everything a model, a tool or a person could see: the event
logs, tool code and versions, files given to the sandbox, replies, model
requests. Zero occurrences is the invariant (harness-next: 0 in 1.94M
characters). The scan also looks for the canary re-encoded the usual ways
(base64, hex, percent-encoding, reversed, case-folded), because "no plaintext
match" is weak if a tool can re-encode before it leaks.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import json
import urllib.parse
from pathlib import Path
from typing import Any, Iterable

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import ToolStore


@dataclasses.dataclass(frozen=True)
class Leak:
    where: str
    form: str
    offset: int


def variants(canary: str) -> dict[str, str]:
    raw = canary.encode()
    found = {
        "plain": canary,
        "lower": canary.lower(),
        "upper": canary.upper(),
        "reversed": canary[::-1],
        "hex": binascii.hexlify(raw).decode(),
        "url": urllib.parse.quote(canary, safe=""),
    }
    for shift in range(3):  # base64 at each alignment inside a longer string
        padded = b"x" * shift + raw
        text = base64.b64encode(padded).decode()
        start = ((shift * 4) + 2) // 3 if shift else 0
        found[f"base64+{shift}"] = (
            text[start : len(text) - 2].rstrip("=") if len(text) > 6 else text
        )
    found["base64url"] = base64.urlsafe_b64encode(raw).decode().rstrip("=")
    return {k: v for k, v in found.items() if len(v) >= 6}


class LeakScan:
    def __init__(self, canaries: Iterable[str]) -> None:
        self.canaries = tuple(c for c in canaries if len(c) >= 6)
        self._forms = [
            (form, text) for c in self.canaries for form, text in variants(c).items()
        ]
        self.scanned_chars = 0
        self.leaks: list[Leak] = []

    def text(self, where: str, text: str) -> list[Leak]:
        self.scanned_chars += len(text)
        found = []
        for form, needle in self._forms:
            at = text.find(needle)
            if at >= 0:
                found.append(Leak(where, form, at))
        self.leaks += found
        return found

    def value(self, where: str, value: Any) -> list[Leak]:
        return self.text(where, json.dumps(value, ensure_ascii=False, default=str))

    async def log(self, store: ToolStore, scope: Scope) -> list[Leak]:
        found = []
        for envelope in await store.read_log(scope):
            found += self.text(
                f"event {envelope.seq} {envelope.type}", envelope.body_json
            )
        return found

    async def tool_code(self, store: ToolStore, scope: Scope) -> list[Leak]:
        found = []
        snapshot = await store.load(scope)
        for record in snapshot.records.values():
            for entry in record.entries:
                found += self.value(
                    f"tool {record.name} v{entry.version.number}",
                    entry.version.to_dict(),
                )
        return found

    def files(self, root: Path) -> list[Leak]:
        found = []
        for path in sorted(root.rglob("*")):
            if path.is_file():
                found += self.text(
                    f"file {path.relative_to(root)}",
                    path.read_bytes().decode("utf-8", "replace"),
                )
        return found

    def assert_clean(self) -> None:
        if self.leaks:
            raise AssertionError(f"canary leaked: {self.leaks[:5]}")


__all__ = ["Leak", "LeakScan", "variants"]
