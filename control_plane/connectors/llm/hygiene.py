"""LLM gateway hygiene: attribution tags, a PII scrubber port, a guard hook.

Additive and off by default: nothing here runs unless a deployment builds a
``GatewayHygiene`` and passes it in. Three independent pieces.

- ``CallTags`` and ``tag_config``: every model call can carry who and what it
  was for (tenant, user, client, run, tool or skill, use case) as tracing
  metadata and tags, so cost and failures are attributable.
- ``PiiScrubber``: a port. ``PatternPiiScrubber`` is a simple default
  (emails, phone numbers, national ids, card numbers that pass Luhn, IPv4
  addresses); ``ServicePiiScrubber`` wraps any callable (a PII service) with
  the same interface and falls back to the pattern scrubber when the service
  fails. It is infrastructure at the gateway, not agent logic: the agent's
  decisions never depend on it. ``scrub(text) -> str`` matches the adaptive
  harness's ``Scrubber`` port, so one object serves both.
- ``Guard``: a port for a small guard model with a latency budget. ``screen``
  runs it under ``budget_ms`` (default 100) and either fails open (default:
  a slow guard never stalls a turn, the timeout is counted) or closed.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import hashlib
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional

# ---------- attribution ----------


@dataclasses.dataclass(frozen=True)
class CallTags:
    tenant: str = ""
    user: str = ""
    client: str = ""
    run: str = ""
    #: the tool or skill the call was made for ("" = the agent's own turn)
    tool: str = ""
    use_case: str = ""

    def as_metadata(self) -> dict[str, str]:
        return {f"attr_{k}": v for k, v in dataclasses.asdict(self).items() if v}

    def as_tags(self) -> list[str]:
        return [f"{k}:{v}" for k, v in dataclasses.asdict(self).items() if v]

    def with_tool(self, tool: str) -> CallTags:
        return dataclasses.replace(self, tool=tool)


def tag_config(config: Optional[Mapping[str, Any]], tags: CallTags) -> dict[str, Any]:
    """A NEW RunnableConfig carrying ``tags`` in its metadata (merged, never
    overwriting what is there) and in the Langfuse tag list."""
    out = dict(config or {})
    metadata = dict(out.get("metadata") or {})
    for key, value in tags.as_metadata().items():
        metadata.setdefault(key, value)
    existing = list(metadata.get("langfuse_tags") or [])
    metadata["langfuse_tags"] = existing + [
        t for t in tags.as_tags() if t not in existing
    ]
    out["metadata"] = metadata
    return out


# ---------- PII scrubbing ----------


class PiiScrubber(ABC):
    @abstractmethod
    def scrub(self, text: str) -> str: ...

    def kinds(self, text: str) -> tuple[str, ...]:
        """The kinds of PII found in ``text`` (for metrics); default: none known."""
        return ()


_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]?\d{3}[\s.\-]?\d{4}(?!\w)"
)
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CARD = re.compile(r"\b(?:\d[ \-]?){13,19}\b")


def _luhn(digits: str) -> bool:
    total, flip = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if flip:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        flip = not flip
    return total % 10 == 0


class PatternPiiScrubber(PiiScrubber):
    """Replaces PII with ``[kind]`` markers. Conservative on cards (Luhn) and
    IPv4 (each octet <= 255) so ordinary numbers survive."""

    def _find(self, text: str) -> list[tuple[int, int, str]]:
        spans: list[tuple[int, int, str]] = []
        for kind, pattern in (("email", _EMAIL), ("ssn", _SSN)):
            spans += [(m.start(), m.end(), kind) for m in pattern.finditer(text)]
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if 13 <= len(digits) <= 19 and _luhn(digits):
                spans.append((m.start(), m.end(), "card"))
        for m in _IPV4.finditer(text):
            if all(int(p) <= 255 for p in m.group().split(".")):
                spans.append((m.start(), m.end(), "ip"))
        for m in _PHONE.finditer(text):
            spans.append((m.start(), m.end(), "phone"))
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        kept: list[tuple[int, int, str]] = []
        for span in spans:  # drop spans inside an earlier (longer-first) one
            if not kept or span[0] >= kept[-1][1]:
                kept.append(span)
        return kept

    def scrub(self, text: str) -> str:
        out, last = [], 0
        for start, end, kind in self._find(text):
            out += [text[last:start], f"[{kind}]"]
            last = end
        out.append(text[last:])
        return "".join(out)

    def kinds(self, text: str) -> tuple[str, ...]:
        return tuple(sorted({kind for _, _, kind in self._find(text)}))


class ServicePiiScrubber(PiiScrubber):
    """Wraps a synchronous callable ``text -> text`` (a PII service client).
    Any failure falls back to the pattern scrubber, so a service outage never
    lets PII through unscrubbed and never fails the call."""

    def __init__(
        self,
        service: Callable[[str], str],
        fallback: Optional[PiiScrubber] = None,
    ) -> None:
        self.service = service
        self.fallback = fallback or PatternPiiScrubber()
        self.failures = 0

    def scrub(self, text: str) -> str:
        try:
            return self.service(text)
        except Exception:
            self.failures += 1
            return self.fallback.scrub(text)

    def kinds(self, text: str) -> tuple[str, ...]:
        return self.fallback.kinds(text)


# ---------- guard model ----------


@dataclasses.dataclass(frozen=True)
class GuardVerdict:
    allow: bool = True
    #: a short machine-readable category (the guard model's own label)
    category: str = ""
    reason: str = ""


class Guard(ABC):
    """A small model that screens text. ``direction`` is ``input`` or ``output``."""

    @abstractmethod
    async def check(self, text: str, *, direction: str) -> GuardVerdict: ...


@dataclasses.dataclass(frozen=True)
class Screened:
    allow: bool
    #: ok | blocked | timeout | error | skipped
    status: str
    elapsed_ms: float
    category: str = ""
    reason: str = ""
    #: the verdict came from the content-hash cache (no guard call)
    cached: bool = False


@dataclasses.dataclass
class GuardStats:
    calls: int = 0
    blocked: int = 0
    timeouts: int = 0
    errors: int = 0
    cache_hits: int = 0
    total_ms: float = 0.0
    #: time a screen added to a turn (ms), newest last, bounded; see ``percentile``
    added_ms: collections.deque = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=10_000)
    )

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.calls if self.calls else 0.0

    def percentile(self, q: float) -> float:
        """The ``q`` quantile (0-1) of the added latency samples, 0 with none."""
        if not self.added_ms:
            return 0.0
        ordered = sorted(self.added_ms)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


# ---------- per-source policy ----------

#: Where text comes from. ``user_input``: the user's message; ``tool_output``: a
#: tool result about to reach the model. (Model output is streamed to the user
#: while it is generated, so it cannot be un-sent; what a guard can still do is
#: stop the tool calls it asked for: that is the ``parallel`` mode below.)
SOURCES = ("user_input", "tool_output")


@dataclasses.dataclass(frozen=True)
class SourcePolicy:
    """What the guard does for one source of text."""

    screen: bool = True
    #: the budget: ``inline`` waits at most this long BEFORE the model call;
    #: ``parallel`` waits at most this long AFTER the model call finished
    #: (the guard ran beside it, so it is usually free)
    budget_ms: int = 100
    #: True: a slow or broken guard lets the text through (counted); False: it
    #: blocks. Per source because "the guard is down" means different things.
    fail_open: bool = True
    #: ``inline``: screen first, a block withholds the text from the model;
    #: ``parallel``: screen while the model runs, a block drops the tool calls
    #: the model made (the model did see the text: weaker, but costs no time)
    mode: Literal["inline", "parallel"] = "parallel"
    #: the guard model's categories that block (it only labels; this is policy)
    block: frozenset = frozenset({"injection", "unsafe"})


def default_sources() -> dict[str, SourcePolicy]:
    return {
        # the user is the principal: only clearly harmful requests stop
        "user_input": SourcePolicy(block=frozenset({"unsafe"})),
        # tool results are the indirect-injection path
        "tool_output": SourcePolicy(block=frozenset({"injection", "unsafe"})),
    }


@dataclasses.dataclass(frozen=True)
class ScrubPolicy:
    """What a scrubber failure does, per use. ``closed``: the text is replaced
    by a marker (nothing unscrubbed leaves); ``open``: the text passes."""

    logs: Literal["closed", "open"] = "closed"
    tool_output: Literal["closed", "open"] = "open"


class FailClosedScrubber(PiiScrubber):
    """``inner`` with a failure policy: on an exception the text is replaced
    by a marker (``closed``) or returned unchanged (``open``); both are counted."""

    MARKER = "[redacted: scrubber failed]"

    def __init__(self, inner: PiiScrubber, mode: str = "closed") -> None:
        self.inner = inner
        self.mode = mode
        self.failures = 0

    def scrub(self, text: str) -> str:
        try:
            return self.inner.scrub(text)
        except Exception:
            self.failures += 1
            return self.MARKER if self.mode == "closed" else text

    def kinds(self, text: str) -> tuple[str, ...]:
        try:
            return self.inner.kinds(text)
        except Exception:
            return ()


class ChainedScrubber:
    """Applies several scrubbers in order (``scrub(text) -> str`` each); the
    adaptive harness's exact-value ``Scrubber`` and a PII scrubber share it."""

    def __init__(self, *scrubbers: Any) -> None:
        self.scrubbers = tuple(s for s in scrubbers if s is not None)

    def scrub(self, text: str) -> str:
        for scrubber in self.scrubbers:
            text = scrubber.scrub(text)
        return text


class VerdictCache:
    """A bounded LRU of guard verdicts keyed by the hash of direction + text:
    the same tool result or message screened twice costs one guard call."""

    def __init__(self, size: int = 2048) -> None:
        self.size = size
        self._items: collections.OrderedDict[str, GuardVerdict] = (
            collections.OrderedDict()
        )

    @staticmethod
    def key(text: str, direction: str) -> str:
        return hashlib.sha256(f"{direction}\x00{text}".encode()).hexdigest()

    def get(self, key: str) -> Optional[GuardVerdict]:
        verdict = self._items.get(key)
        if verdict is not None:
            self._items.move_to_end(key)
        return verdict

    def put(self, key: str, verdict: GuardVerdict) -> None:
        self._items[key] = verdict
        self._items.move_to_end(key)
        while len(self._items) > self.size:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


@dataclasses.dataclass
class GatewayHygiene:
    """The deployment's hygiene settings; every field defaults to off."""

    scrubber: Optional[PiiScrubber] = None
    guard: Optional[Guard] = None
    guard_budget_ms: int = 100
    #: True: a guard that is slow or broken lets the text through (counted);
    #: False: it blocks
    fail_open: bool = True
    stats: GuardStats = dataclasses.field(default_factory=GuardStats)
    #: per-source policy for ``screen_source`` (see ``SourcePolicy``)
    sources: dict[str, SourcePolicy] = dataclasses.field(
        default_factory=default_sources
    )
    scrub_policy: ScrubPolicy = dataclasses.field(default_factory=ScrubPolicy)
    #: PII-scrub what is recorded (event log, traces) / what tools return
    scrub_logs: bool = False
    scrub_tool_outputs: bool = False
    cache: Optional[VerdictCache] = dataclasses.field(default_factory=VerdictCache)
    #: longest text sent to the guard (head and tail are kept)
    max_chars: int = 6000
    by_source: dict[str, GuardStats] = dataclasses.field(default_factory=dict)

    def scrub(self, text: str) -> str:
        return self.scrubber.scrub(text) if self.scrubber is not None else text

    def log_scrubber(self) -> Optional[PiiScrubber]:
        """The PII scrubber for logs and traces (None when off or none set)."""
        if not self.scrub_logs or self.scrubber is None:
            return None
        return FailClosedScrubber(self.scrubber, self.scrub_policy.logs)

    def output_scrubber(self) -> Optional[PiiScrubber]:
        """The PII scrubber for what tools return (None when off or none set)."""
        if not self.scrub_tool_outputs or self.scrubber is None:
            return None
        return FailClosedScrubber(self.scrubber, self.scrub_policy.tool_output)

    def policy_for(self, source: str) -> SourcePolicy:
        return self.sources.get(source) or SourcePolicy(screen=False)

    @property
    def screening(self) -> bool:
        return self.guard is not None and any(p.screen for p in self.sources.values())

    def clip(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        head = int(self.max_chars * 0.7)
        return text[:head] + "\n...\n" + text[-(self.max_chars - head) :]

    async def screen_source(
        self, source: str, text: str, *, budget_ms: Optional[float] = None
    ) -> Screened:
        """Screen ``text`` under the policy of ``source``: its budget, its
        fail-open/closed rule, its block categories, the verdict cache. A
        verdict that is not benign but whose category the source does not
        block is allowed (the guard labels, the policy decides). ``budget_ms``
        overrides the policy's budget (``parallel`` mode runs the guard to a
        hard ceiling and applies the policy budget when it collects)."""
        policy = self.policy_for(source)
        if self.guard is None or not policy.screen:
            return Screened(True, "skipped", 0.0)
        text = self.clip(text)
        stats = self.by_source.setdefault(source, GuardStats())
        key = VerdictCache.key(text, source) if self.cache is not None else ""
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats.cache_hits += 1
                stats.cache_hits += 1
                return self._decide(policy, "ok", hit, 0.0, cached=True)
        status, verdict, elapsed = await self._run_guard(
            text, source, policy.budget_ms if budget_ms is None else budget_ms
        )
        stats.calls += 1
        stats.total_ms += elapsed
        stats.timeouts += status == "timeout"
        stats.errors += status == "error"
        if verdict is not None and status == "ok" and self.cache is not None:
            self.cache.put(key, verdict)
        return self._decide(policy, status, verdict, elapsed)

    @staticmethod
    def _decide(
        policy: SourcePolicy,
        status: str,
        verdict: Optional[GuardVerdict],
        elapsed: float,
        *,
        cached: bool = False,
    ) -> Screened:
        if status in ("timeout", "error") or verdict is None:
            return Screened(policy.fail_open, status, elapsed)
        blocked = not verdict.allow and verdict.category in policy.block
        return Screened(
            not blocked,
            "blocked" if blocked else "ok",
            elapsed,
            verdict.category,
            verdict.reason,
            cached,
        )

    def note_added(self, source: str, ms: float) -> None:
        """Record time a screen added to a turn (what a user waited)."""
        self.stats.added_ms.append(ms)
        self.by_source.setdefault(source, GuardStats()).added_ms.append(ms)

    async def _run_guard(
        self, text: str, direction: str, budget_ms: float
    ) -> tuple[str, Optional[GuardVerdict], float]:
        """``(ok|timeout|error, verdict, elapsed_ms)`` under ``budget_ms``."""
        assert self.guard is not None
        started = time.perf_counter()
        self.stats.calls += 1
        status, verdict = "ok", None
        try:
            verdict = await asyncio.wait_for(
                self.guard.check(text, direction=direction), budget_ms / 1000
            )
            if not verdict.allow:
                self.stats.blocked += 1
        except asyncio.TimeoutError:
            status = "timeout"
            self.stats.timeouts += 1
        except Exception:
            status = "error"
            self.stats.errors += 1
        elapsed = (time.perf_counter() - started) * 1000
        self.stats.total_ms += elapsed
        return status, verdict, elapsed

    async def screen(self, text: str, *, direction: str = "output") -> Screened:
        """One check under the deployment-wide budget and fail-open flag."""
        if self.guard is None:
            return Screened(True, "skipped", 0.0)
        status, verdict, elapsed = await self._run_guard(
            text, direction, self.guard_budget_ms
        )
        if verdict is None:
            return Screened(self.fail_open, status, elapsed)
        return Screened(
            verdict.allow,
            "ok" if verdict.allow else "blocked",
            elapsed,
            verdict.category,
            verdict.reason,
        )


class CallableGuard(Guard):
    """A guard from an async callable ``(text, direction) -> GuardVerdict``
    (for a model-backed guard built elsewhere, or a test double)."""

    def __init__(self, fn: Callable[[str, str], Awaitable[GuardVerdict]]) -> None:
        self.fn = fn

    async def check(self, text: str, *, direction: str) -> GuardVerdict:
        return await self.fn(text, direction)


__all__ = [
    "CallTags",
    "CallableGuard",
    "ChainedScrubber",
    "FailClosedScrubber",
    "GatewayHygiene",
    "Guard",
    "GuardStats",
    "GuardVerdict",
    "PatternPiiScrubber",
    "PiiScrubber",
    "SOURCES",
    "ScrubPolicy",
    "Screened",
    "ServicePiiScrubber",
    "SourcePolicy",
    "VerdictCache",
    "default_sources",
    "tag_config",
]
